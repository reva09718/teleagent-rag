"""Query Agent — intent parsing, terminology expansion, query enhancement."""

import re
from typing import Dict, List, Optional, Tuple

from ..ingestion.keyword_index import tokenize


TELECOM_GLOSSARY = {
    'gnb': 'gNodeB (5G base station)',
    'enb': 'eNodeB (4G base station)',
    'ue': 'User Equipment',
    'rrc': 'Radio Resource Control',
    'en-dc': 'E-UTRA-NR Dual Connectivity',
    'nsa': 'Non-Standalone Access',
    'sa': 'Standalone Access',
    'xn': 'Xn interface (inter-gNB)',
    'ngap': 'NG Application Protocol',
    'nas': 'Non-Access Stratum',
    'prach': 'Physical Random Access Channel',
    'pusch': 'Physical Uplink Shared Channel',
    'pdsch': 'Physical Downlink Shared Channel',
    'mimo': 'Multiple Input Multiple Output',
    'csi-rs': 'Channel State Information Reference Signal',
    'ssb': 'SS/PBCH Block',
    'ran': 'Radio Access Network',
    'ngc': 'Next Generation Core',
    'amf': 'Access and Mobility Management Function',
    'smf': 'Session Management Function',
    'upf': 'User Plane Function',
    'qos': 'Quality of Service',
    'sla': 'Service Level Agreement',
}


class QueryAgent:
    """Parses user queries: intent detection, terminology expansion, sub-query decomposition."""

    def __init__(self):
        self.glossary = TELECOM_GLOSSARY

    def parse(self, query: str) -> Dict:
        """Parse a telecom query into structured representation."""
        intent = self._detect_intent(query)
        expanded = self._expand_terminology(query)
        sub_queries = self._decompose(query, intent)

        return {
            'original': query,
            'intent': intent,
            'expanded_terms': expanded,
            'sub_queries': sub_queries,
            'search_query': self._build_search_query(query, expanded)
        }

    def abbreviation_lookup(self, query: str) -> Optional[Tuple[str, str]]:
        """Recognize short requests for the meaning of one known abbreviation."""
        question = query.strip().rstrip("?.").strip().casefold()
        match = re.fullmatch(r"what does ([\w-]+) stand for", question)
        term = match[1] if match else re.sub(r"^(?:what is |define )", "", question)
        expansion = self.glossary.get(term)
        return (term, expansion) if expansion else None

    def _detect_intent(self, query: str) -> str:
        """Classify query intent."""
        q = query.lower()

        if any(w in q for w in ['why', 'cause', 'reason', 'fail', 'drop', 'error', 'alarm']):
            return 'root_cause_analysis'
        elif any(w in q for w in ['how to', 'configure', 'set up', 'enable', 'optimize']):
            return 'configuration_guidance'
        elif any(w in q for w in ['what is', 'define', 'explain', 'describe', 'meaning']):
            return 'knowledge_lookup'
        elif any(w in q for w in ['compare', 'difference', 'vs', 'versus']):
            return 'comparison'
        elif any(w in q for w in ['when', 'condition', 'trigger', 'scenario']):
            return 'conditional_query'
        else:
            return 'general'

    def _expand_terminology(self, query: str) -> List[str]:
        """Expand abbreviations found in the query."""
        expanded = []
        terms = set(tokenize(query))

        for abbr, full in self.glossary.items():
            if abbr in terms:
                expanded.append(f"{abbr} = {full}")

        return expanded

    def _decompose(self, query: str, intent: str) -> List[str]:
        """Break complex queries into sub-queries."""
        if intent == 'root_cause_analysis':
            return [
                query,
                f"What are the common failure modes related to this?",
                f"What 3GPP specifications cover this procedure?"
            ]
        elif intent == 'configuration_guidance':
            return [
                query,
                f"What are the configuration parameters involved?",
                f"What are the prerequisites for this configuration?"
            ]
        else:
            return [query]

    def _build_search_query(self, query: str, expanded: List[str]) -> str:
        """Build an enhanced search query."""
        if expanded:
            terms = ' '.join([term.split(' = ', 1)[1] for term in expanded[:3]])
            return f"{query} {terms}"
        return query
