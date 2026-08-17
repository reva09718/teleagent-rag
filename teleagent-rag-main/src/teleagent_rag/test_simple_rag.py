"""Quick test — Simple RAG pipeline with hardcoded 3GPP samples.

Run: python -m src.teleagent_rag.test_simple_rag
"""

import os
import sys
import yaml
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SAMPLE_3GPP_TEXT = """
5.3.5 RRC Reconfiguration
The purpose of this procedure is to modify an RRC connection, e.g. to establish/modify/release radio bearers, to perform reconfiguration of MAC/PHY parameters, to add/modify/release SCells, to add/modify/release SCell groups, to configure/release DAPS, to configure/release conditional handover, to configure/release conditional PSCell change, to perform mobility from NR to E-UTRA, to setup/modify/release measurements, to add/modify/release reporting configurations, to modify the PDSCH/PUSCH/SPS configuration, to modify the configured uplink grant, to modify the PUCCH/PUSCH/SRS configuration, to release the PUCCH/PUSCH/SRS configuration, to modify the TCI state, to modify the QCL state, to modify the rate matching pattern, to modify the rate matching pattern for CSI-RS, to add/release spatial relation for PUCCH/SRS, to configure/release LBT failure, to perform RACH attempt on SpCell, to update CG-SDT configuration, to update SDT related configuration, to request CSI reporting, to configure/release SSB grouping, to configure/release DL PRS, to configure/release UL Ranging, to configure/release multicast SCG, to request positioning SRS.

5.3.5.3a Conditional Reconfiguration
The conditional reconfiguration functionality is used to prepare RRC reconfiguration commands that are executed by the UE when one or more execution conditions are met. For conditional handover, the source gNB may provide the UE with conditional reconfiguration containing at least one target gNB. For conditional PSCell change, the source MN may provide the UE with conditional reconfiguration containing at least one candidate SN. The conditional reconfiguration includes: a) one or more target gNBs or candidate SNs; b) for each target gNB or candidate SN: the RRC reconfiguration to be applied; the execution condition(s).

5.3.5.4 T304 expiry
Upon T304 expiry, the UE shall: 1> perform the actions upon going to RRC_IDLE as specified in 5.3.11.7, with release cause 'other'.

5.3.11 RRC Connection Release
The purpose of this procedure is to release the RRC connection including all radio bearers and all radio resources. The network initiates the RRC connection release procedure by transmitting an RRCRelease message.

5.3.11.7 Actions upon going to RRC_IDLE
The UE shall: 1> reset MAC; 1> stop all timers that are running except T320, T325 and T330; 1> if entering RRC_IDLE from RRC_CONNECTED: 2> release the stored UE radio access capability information or the equivalent SNPN specific UE radio access capability information, if any.

6.2 Random Access Procedure
The purpose of this procedure is: initial access and RRC connection establishment; handover; scheduling request; RRC connection re-establishment; beam failure recovery; SI request; positioning. The random access procedure is performed as follows: 1> the UE selects a SS/PBCH block or a CSI-RS; 1> the UE selects a RA preamble; 1> the UE transmits the RA preamble on the PRACH; 1> the UE monitors for a RA response; 1> if the RA response is received: 2> the UE applies the received TA; 2> the UE transmits the scheduled message.

7.3 Handover
The purpose of this procedure is to hand over the UE from a source gNB to a target gNB. The source gNB initiates the handover by sending an RRCReconfiguration message to the UE. The RRCReconfiguration message may include: mobility control information; radio resource configuration; measurement configuration; security configuration.

8.3 Beam Failure Recovery
The purpose of this procedure is to recover from beam failure. The UE shall: 1> initiate a Random Access procedure on the selected beam; 1> if the Random Access procedure is successful: 2> declare the beam failure recovery as successful.
"""


def run_test():
    """Test the simple RAG pipeline end-to-end."""
    from src.teleagent_rag.ingestion.chunker import chunk_by_sentences
    from src.teleagent_rag.ingestion.embedder import Embedder
    from src.teleagent_rag.ingestion.indexer import VectorStore

    print("\n" + "="*60)
    print("  TeleAgent-RAG — Step 3a: Simple RAG Test")
    print("="*60 + "\n")

    # Step 1: Chunk the sample text
    print("[1/4] Chunking 3GPP sample text...")
    chunks = chunk_by_sentences(SAMPLE_3GPP_TEXT, chunk_size=300, overlap=50)
    print(f"  Created {len(chunks)} chunks")

    # Step 2: Embed chunks
    print("[2/4] Embedding chunks with BGE-Large...")
    embedder = Embedder()
    texts = [c['text'] for c in chunks]
    embeddings = embedder.embed(texts)
    print(f"  Embeddings shape: {embeddings.shape}")

    # Step 3: Build FAISS index
    print("[3/4] Building FAISS index...")
    os.makedirs("data/faiss_indexes", exist_ok=True)
    store = VectorStore(
        index_path="data/faiss_indexes/test.index",
        metadata_path="data/faiss_indexes/test_meta.json"
    )
    store.build(embeddings, chunks)
    print(f"  Index built with {store.index.ntotal} vectors")

    # Step 4: Test queries
    print("[4/4] Testing queries...\n")
    test_queries = [
        "What is RRC Reconfiguration?",
        "What happens when T304 expires?",
        "How does the random access procedure work?",
        "What is beam failure recovery?",
    ]

    for query in test_queries:
        print(f"Q: {query}")
        results = store.search(embedder.embed_query(query), k=2)
        for i, r in enumerate(results):
            print(f"  [{i+1}] (dist: {r['distance']:.4f}) {r['text'][:120]}...")
        print()

    print("="*60)
    print("  Step 3a complete — RAG retrieval working!")
    print("="*60)


if __name__ == "__main__":
    run_test()
