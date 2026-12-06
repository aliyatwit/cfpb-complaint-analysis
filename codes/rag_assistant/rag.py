"""RAG engine for the CFPB complaint chatbot.

Pipeline for each question:
  1. parse   - find themes, products, companies and dates in the question
  2. facts   - compute exact counts/shares from the labelled complaint table
  3. retrieve- find similar real narratives in the embedding index
  4. generate- Claude, ChatGPT or a local model (llm.py) writes the answer
               from 2 + 3 only
If the chosen LLM is unavailable, the computed facts are returned instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

import config as C
from llm import LLMError, generate

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
FOLLOW_UP = re.compile(r"^(and|what about|how about|same|also|for)\b|\b(it|that|those|them)\b", re.I)


@dataclass
class Query:
    text: str
    themes: list = field(default_factory=list)
    products: list = field(default_factory=list)
    companies: list = field(default_factory=list)
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    out_of_range: list = field(default_factory=list)


class ComplaintRAG:
    def __init__(self):
        self.df = pd.read_parquet(C.COMPLAINTS_PARQUET)
        self.credit = self.df[self.df["product_group"] == C.CREDIT_GROUP]
        self.index = pd.read_parquet(C.INDEX_META_PARQUET)
        self.emb = np.load(C.INDEX_EMB_NPY)
        self.classifier = joblib.load(C.CLASSIFIER_PATH)
        self._encoder = None
        self.data_start = self.df["date"].min()
        self.data_end = self.df["date"].max()
        self.last_query: Query | None = None

    # ------------------------------------------------------------------
    # 1. Parse the question
    # ------------------------------------------------------------------
    @staticmethod
    def _match(text, synonyms):
        found = []
        for key, words in synonyms.items():
            if any(re.search(rf"\b{re.escape(w)}\b", text) for w in words):
                found.append(key)
        return found

    def parse(self, question: str) -> Query:
        t = question.lower()
        q = Query(text=question)
        q.themes = self._match(t, C.THEME_SYNONYMS)
        # "dispute" is generic; only keep the bureau-dispute theme if nothing else matched
        if len(q.themes) > 1 and "Bureau account disputes" in q.themes:
            q.themes.remove("Bureau account disputes")
        q.products = self._match(t, C.PRODUCT_SYNONYMS)
        q.companies = self._match(t, C.COMPANY_ALIASES)
        # Themes only exist for credit reporting. If the user named another
        # product (e.g. "debt collection complaints") answer at product level.
        if any(p != C.CREDIT_GROUP for p in q.products) and C.CREDIT_GROUP not in q.products:
            q.themes = []

        # Dates: "March 2023" style first, then bare years
        dates = []
        for mon, year in re.findall(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(20\d\d)\b", t):
            start = pd.Timestamp(int(year), MONTHS[mon], 1)
            dates.append((start, start + pd.offsets.MonthEnd(0)))
        t_no_months = re.sub(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+20\d\d\b", " ", t)
        for year in re.findall(r"\b(20\d\d)\b", t_no_months):
            dates.append((pd.Timestamp(int(year), 1, 1), pd.Timestamp(int(year), 12, 31)))

        if dates:
            q.start = min(d[0] for d in dates)
            q.end = max(d[1] for d in dates)
            for s, e in dates:
                if e < self.data_start or s > self.data_end:
                    q.out_of_range.append(f"{s:%Y-%m} to {e:%Y-%m}")

        # Short follow-ups ("what about Experian?") inherit the previous context
        prev = self.last_query
        if prev and FOLLOW_UP.search(t):
            q.themes = q.themes or prev.themes
            q.products = q.products or prev.products
            if q.start is None:
                q.start, q.end = prev.start, prev.end
            if not q.companies and not re.search(r"\b(all|overall|total)\b", t):
                q.companies = prev.companies

        q.start = max(q.start, self.data_start) if q.start is not None else self.data_start
        q.end = min(q.end, self.data_end) if q.end is not None else self.data_end
        return q

    # ------------------------------------------------------------------
    # 2. Facts: exact statistics from the full labelled table
    # ------------------------------------------------------------------
    def _period_key(self, q: Query, dates: pd.Series) -> pd.Series:
        months = (q.end.year - q.start.year) * 12 + q.end.month - q.start.month + 1
        if months <= 13:
            return dates.dt.to_period("M").astype(str)
        return dates.dt.year.astype(str)

    def _months_covered(self, period: str) -> int:
        if len(period) == 4:  # a year
            year = int(period)
            first = max(pd.Timestamp(year, 1, 1), self.data_start)
            last = min(pd.Timestamp(year, 12, 31), self.data_end)
            return (last.year - first.year) * 12 + last.month - first.month + 1
        return 1

    def facts(self, q: Query) -> tuple[str, pd.DataFrame | None]:
        lines = [
            f"DATA: CFPB complaints with a published consumer narrative, "
            f"{self.data_start:%B %Y} to {self.data_end:%B %Y}. "
            f"Complaints without a narrative are not included.",
            f"PERIOD ASKED: {q.start:%B %Y} to {q.end:%B %Y}.",
        ]
        if q.out_of_range:
            lines.append(f"NOT COVERED: {', '.join(q.out_of_range)} is outside the available data.")
        if q.start > q.end:  # every requested period is outside the data
            lines[1] = "PERIOD ASKED: entirely outside the available data; no statistics can be given."
            return "\n".join(lines), None
        if self.data_end.month != 12 and q.end.year == self.data_end.year:
            lines.append(f"NOTE: {self.data_end.year} only has data through {self.data_end:%B}, "
                         f"so compare monthly averages, not yearly totals, for {self.data_end.year}.")

        window = self.df[self.df["date"].between(q.start, q.end)]
        if q.companies:
            window = window[window["company"].isin(q.companies)]
            lines.append(f"COMPANY FILTER: {', '.join(q.companies)}.")

        table = None
        if q.themes:
            credit = window[window["product_group"] == C.CREDIT_GROUP]
            key = self._period_key(q, credit["date"])
            total = credit.groupby(key).size().rename("credit_complaints")
            for theme in q.themes:
                hits = credit[credit["theme"] == theme]
                count = hits.groupby(self._period_key(q, hits["date"])).size()
                tbl = pd.DataFrame({"complaints": count}).join(total, how="right").fillna(0)
                tbl["share_%"] = (tbl["complaints"] / tbl["credit_complaints"] * 100).round(1)
                tbl["months"] = [self._months_covered(p) for p in tbl.index]
                tbl["monthly_avg"] = (tbl["complaints"] / tbl["months"]).round(0)
                tbl = tbl.astype({"complaints": int, "credit_complaints": int})
                tbl.index.name = "period"
                table = tbl if table is None else table
                lines.append(f"\nTHEME: {theme} (credit-reporting complaints, labelled by the NLP classifier)")
                lines.append(tbl.to_string())
                if len(tbl) >= 2:
                    a, b = tbl.iloc[0], tbl.iloc[-1]
                    avg_change = (b["monthly_avg"] - a["monthly_avg"]) / max(a["monthly_avg"], 1) * 100
                    lines.append(
                        f"CHANGE {tbl.index[0]} -> {tbl.index[-1]}: monthly average "
                        f"{a['monthly_avg']:,.0f} -> {b['monthly_avg']:,.0f} ({avg_change:+.1f}%); "
                        f"share of credit-reporting complaints {a['share_%']}% -> {b['share_%']}% "
                        f"({b['share_%'] - a['share_%']:+.1f} percentage points)."
                    )
                if not hits.empty:
                    monthly = hits.groupby(hits["date"].dt.to_period("M")).size()
                    lines.append(f"PEAK MONTH: {monthly.idxmax()} with {monthly.max():,} complaints.")
                    if not q.companies:
                        top = hits["company"].value_counts().head(3)
                        lines.append("TOP COMPANIES: " + "; ".join(f"{c} ({n:,})" for c, n in top.items()))
                    top_issue = hits["sub_issue"].fillna(hits["issue"]).value_counts().head(3)
                    lines.append("MOST COMMON CFPB SUB-ISSUES: " + "; ".join(f"{i} ({n:,})" for i, n in top_issue.items()))
        else:
            groups = q.products or sorted(window["product_group"].dropna().unique())
            sub = window[window["product_group"].isin(groups)]
            key = self._period_key(q, sub["date"])
            tbl = pd.crosstab(key, sub["product_group"])
            tbl.index.name = "period"
            table = tbl
            lines.append("\nCOMPLAINTS BY PRODUCT GROUP:")
            lines.append(tbl.to_string())
            for g in groups:
                top = sub[sub["product_group"] == g]["issue"].value_counts().head(3)
                lines.append(f"TOP ISSUES ({g}): " + "; ".join(f"{i} ({n:,})" for i, n in top.items()))
            if C.CREDIT_GROUP in groups:
                themes = (sub[sub["product_group"] == C.CREDIT_GROUP]["theme"]
                          .value_counts(normalize=True).mul(100).round(1).head(6))
                lines.append("CREDIT-REPORTING THEMES (% of period): " +
                             "; ".join(f"{t} {s}%" for t, s in themes.items()))
        return "\n".join(lines), table

    # ------------------------------------------------------------------
    # 3. Retrieve similar narratives
    # ------------------------------------------------------------------
    @property
    def encoder(self):
        if self._encoder is None:
            self._encoder = C.load_encoder()
        return self._encoder

    def search(self, text: str, q: Query | None = None, k: int = 4) -> pd.DataFrame:
        vec = self.encoder.encode([text], normalize_embeddings=True)[0]
        scores = self.emb @ vec
        idx = self.index
        if q is not None:
            masks = [idx["date"].between(min(q.start, q.end), max(q.start, q.end))]
            if q.themes:
                masks.append(idx["theme"].isin(q.themes))
            if q.products:
                masks.append(idx["product_group"].isin(q.products))
            if q.companies:
                masks.append(idx["company"].isin(q.companies))
            # Relax filters from the last one backwards until something matches
            for n in range(len(masks), -1, -1):
                mask = np.logical_and.reduce(masks[:n]) if n else np.ones(len(idx), bool)
                if mask.sum() >= k:
                    break
            scores = np.where(mask, scores, -1)
        top = np.argsort(-scores)[:k]
        out = idx.iloc[top][["row_id", "date", "company", "issue", "theme", "narrative"]].copy()
        out["similarity"] = scores[top].round(3)
        return out

    # ------------------------------------------------------------------
    # 4. Generate: Claude, ChatGPT or a local model writes the answer
    # ------------------------------------------------------------------
    SYSTEM_PROMPT = """You answer questions about U.S. CFPB consumer complaint data for members of the public.

Ground every statement in the FACTS and EXCERPTS supplied with the question; they come from the full complaint database and are the only data you have. Never estimate or invent a number that is not in the FACTS. If the FACTS do not cover the question (a period, product or topic outside the data), say so plainly instead of guessing.

How to answer:
- Answer the question in the first sentence (e.g. "Yes, identity theft complaints increased...").
- For increase/decrease questions give both the complaint volume and the share of credit-reporting complaints, since they can move in opposite directions. When a year is only partly covered, compare monthly averages rather than yearly totals.
- You may quote one or two excerpts as short illustrations, cited like [#12345].
- Finish with one short caveat line (e.g. only complaints with a published narrative are counted).
- Keep it under 180 words, plain language, no tables. This is not legal or financial advice."""

    def ask(self, question: str, provider: str | None = None) -> dict:
        q = self.parse(question)
        self.last_query = q
        facts, table = self.facts(q)
        sources = self.search(question, q)

        excerpts = "\n\n".join(
            f"[#{r.row_id}] {r.date:%Y-%m-%d} | {r.company} | "
            f"{r.theme if pd.notna(r.theme) else r.issue}\n"
            f"{r.narrative[:600]}"
            for r in sources.itertuples()
        )
        user_prompt = (
            f"<facts>\n{facts}\n</facts>\n\n"
            f"<excerpts note=\"real complaint narratives; XXXX = redacted by the CFPB\">\n{excerpts}\n</excerpts>\n\n"
            f"Question: {question}"
        )
        try:
            answer = generate(self.SYSTEM_PROMPT, user_prompt, provider)
            used = provider or C.LLM_PROVIDER
        except LLMError as e:
            used = "none"
            answer = (f"**LLM unavailable:** {e}\n\nHere are the computed facts instead:\n\n"
                      f"```\n{facts}\n```")
        return {"answer": answer, "facts": facts, "table": table, "sources": sources,
                "query": q, "provider": used}

    # ------------------------------------------------------------------
    # Single-complaint classification
    # ------------------------------------------------------------------
    def classify(self, text: str) -> dict:
        proba = self.classifier.predict_proba([C.clean_text(text)])[0]
        probs = dict(sorted(zip(self.classifier.classes_, proba.round(3)), key=lambda x: -x[1]))
        best, conf = next(iter(probs.items()))
        label = best if conf >= C.CONFIDENCE_THRESHOLD else C.UNCLASSIFIED
        return {"label": label, "probabilities": probs, "similar": self.search(text, k=3)}

    def monthly_theme_counts(self) -> pd.DataFrame:
        return pd.crosstab(self.credit["month"], self.credit["theme"])
