"""Build comprehensive 3GPP knowledge base from structured data."""

import os
import json
import yaml
import numpy as np

# Comprehensive 3GPP NR knowledge base — covers all major procedures
KNOWLEDGE_BASE = [
    # RRC Procedures
    {
        "section_id": "5.3.5",
        "title": "RRC Reconfiguration",
        "doc": "TS_38.331",
        "text": "The purpose of this procedure is to modify an RRC connection, e.g. to establish/modify/release radio bearers, to perform reconfiguration of MAC/PHY parameters, to add/modify/release SCells, to add/modify/release SCell groups, to configure/release DAPS, to configure/release conditional handover, to configure/release conditional PSCell change, to perform mobility from NR to E-UTRA, to setup/modify/release measurements, to add/modify/release reporting configurations, to modify the PDSCH/PUSCH/SPS configuration, to modify the configured uplink grant, to modify the PUCCH/PUSCH/SRS configuration, to release the PUCCH/PUSCH/SRS configuration, to modify the TCI state, to modify the QCL state. The network initiates the procedure by sending an RRCReconfiguration message to the UE."
    },
    {
        "section_id": "5.3.5.3a",
        "title": "Conditional Reconfiguration",
        "doc": "TS_38.331",
        "text": "The conditional reconfiguration functionality is used to prepare RRC reconfiguration commands that are executed by the UE when one or more execution conditions are met. For conditional handover, the source gNB may provide the UE with conditional reconfiguration containing at least one target gNB. For conditional PSCell change, the source MN may provide the UE with conditional reconfiguration containing at least one candidate SN. The conditional reconfiguration includes one or more target gNBs or candidate SNs, and for each target gNB or candidate SN: the RRC reconfiguration to be applied and the execution condition(s)."
    },
    {
        "section_id": "5.3.5.4",
        "title": "T304 Expiry",
        "doc": "TS_38.331",
        "text": "Upon T304 expiry, the UE shall perform the actions upon going to RRC_IDLE as specified in 5.3.11.7, with release cause 'other'. T304 is started when the UE receives an RRCReconfiguration message including mobilityControlInfo. The timer is stopped when the UE successfully completes the random access procedure on the target PCell. If the timer expires, the UE declares handover failure and initiates RRC connection re-establishment."
    },
    {
        "section_id": "5.3.11",
        "title": "RRC Connection Release",
        "doc": "TS_38.331",
        "text": "The purpose of this procedure is to release the RRC connection including all radio bearers and all radio resources. The network initiates the RRC connection release procedure by transmitting an RRCRelease message. The UE shall, upon reception of the RRCRelease message, perform the actions upon going to RRC_IDLE as specified in 5.3.11.7. The RRCRelease message may include redirectedCarrierInfo and cellReselectionPriorities."
    },
    {
        "section_id": "5.3.11.7",
        "title": "Actions upon going to RRC_IDLE",
        "doc": "TS_38.331",
        "text": "The UE shall reset MAC, stop all timers that are running except T320, T325 and T330. If entering RRC_IDLE from RRC_CONNECTED, the UE shall release the stored UE radio access capability information or the equivalent SNPN specific UE radio access capability information, if any. The UE shall also release all radio resources, including release of the RLC entities, the MAC configuration and the associated PDCP entities and SDAP entities."
    },
    {
        "section_id": "5.3.3",
        "title": "RRC Connection Establishment",
        "doc": "TS_38.331",
        "text": "The purpose of this procedure is to establish an RRC connection. The UE initiates the procedure by transmitting an RRCSetupRequest message. The network responds with an RRCSetup message containing the radio bearer configuration. The UE then sends an RRCSetupComplete message. Upon successful completion, the UE enters RRC_CONNECTED state. The procedure is initiated when the UE has uplink data to transmit, needs to respond to paging, or needs to perform initial access."
    },
    {
        "section_id": "5.3.7",
        "title": "RRC Connection Re-establishment",
        "doc": "TS_38.331",
        "text": "The purpose of this procedure is to re-establish the RRC connection when the UE detects a radio link failure (RLF) or handover failure. The UE initiates the procedure by transmitting an RRCReestablishmentRequest message. The target gNB responds with an RRCReestablishment message. The UE then sends an RRCReestablishmentComplete message. If the re-establishment fails, the UE goes to RRC_IDLE."
    },
    # Random Access
    {
        "section_id": "6.2",
        "title": "Random Access Procedure",
        "doc": "TS_38.321",
        "text": "The purpose of this procedure is initial access and RRC connection establishment, handover, scheduling request, RRC connection re-establishment, beam failure recovery, SI request, positioning. The random access procedure is performed as follows: the UE selects a SS/PBCH block or a CSI-RS, selects a RA preamble, transmits the RA preamble on the PRACH, monitors for a RA response. If the RA response is received the UE applies the received TA and transmits the scheduled message. The procedure can be contention-based or contention-free."
    },
    {
        "section_id": "6.2.2",
        "title": "Random Access Preamble Selection",
        "doc": "TS_38.321",
        "text": "The UE shall select a RA preamble index from the RA preamble sequence. If the UE has a valid PDCCH order, the UE shall select the RA preamble index indicated in the PDCCH order. Otherwise, the UE shall select an RA preamble index from the group A or group B, depending on the path loss and the size of the MSG3 payload. Group A is for smaller payloads with lower path loss, Group B is for larger payloads or higher path loss."
    },
    {
        "section_id": "6.2.3",
        "title": "Random Access Response Window",
        "doc": "TS_38.321",
        "text": "The UE shall monitor the PDCCH for a Random Access Response identified by the RA-RNTI during the RA Response window. The RA Response window starts at the subframe that contains the end of the PRACH transmission plus three subframes and has a length of ra-ResponseWindowSize subframes. If no response is received within the window, the UE increments the preamble transmission counter and retries."
    },
    # Handover
    {
        "section_id": "7.3",
        "title": "Handover",
        "doc": "TS_38.300",
        "text": "The purpose of this procedure is to hand over the UE from a source gNB to a target gNB. The source gNB initiates the handover by sending an RRCReconfiguration message to the UE. The RRCReconfiguration message may include mobility control information, radio resource configuration, measurement configuration, and security configuration. The handover can be intra-frequency or inter-frequency, and can involve conditional preparation."
    },
    {
        "section_id": "7.3.1",
        "title": "Handover Preparation",
        "doc": "TS_38.300",
        "text": "The source gNB sends a HandoverRequest message to the target gNB via the Xn interface. The HandoverRequest message includes the UE context information, the target cell ID, and the cause of the handover. The target gNB performs admission control and sends a HandoverRequestAcknowledge message back to the source gNB. The acknowledge message includes the RRCReconfiguration message to be sent to the UE."
    },
    {
        "section_id": "7.3.2",
        "title": "Handover Execution",
        "doc": "TS_38.300",
        "text": "After receiving the HandoverRequestAcknowledge, the source gNB sends the RRCReconfiguration message to the UE with the mobilityControlInfo. The UE detaches from the source cell, performs random access on the target cell, and sends RRCReconfigurationComplete to the target gNB. The target gNB sends a UEContextRelease message to the source gNB to release resources."
    },
    # Beam Management
    {
        "section_id": "8.3",
        "title": "Beam Failure Recovery",
        "doc": "TS_38.300",
        "text": "The purpose of this procedure is to recover from beam failure. The UE shall initiate a Random Access procedure on the selected beam. If the Random Access procedure is successful, the UE declares the beam failure recovery as successful. Beam failure is detected when the UE receives a maximum number of consecutive beam failure instance indications from the lower layers. The UE selects a new beam from the SSB or CSI-RS candidates."
    },
    {
        "section_id": "8.1",
        "title": "Beam Management",
        "doc": "TS_38.300",
        "text": "Beam management is a set of L1/L2 procedures to acquire and maintain a set of TRP Tx beams and UE Rx beams that can be used for DL and UL transmission. The procedures include beam sweeping, beam measurement, beam determination, and beam reporting. The UE measures SSB or CSI-RS and reports the best beam to the gNB. The gNB uses this information for beam selection and scheduling."
    },
    # PDCP/RLC/MAC
    {
        "section_id": "5.2",
        "title": "PDCP Procedures",
        "doc": "TS_38.323",
        "text": "The PDCP layer is responsible for transfer of user plane and control plane data, header compression, integrity protection, and ciphering. The PDCP entity is associated with one or two RLC entities depending on the radio bearer. For split bearers, the PDCP entity is associated with two RLC entities, one for each leg of the split bearer. PDCP supports in-order delivery and duplicate detection."
    },
    {
        "section_id": "5.4",
        "title": "RLC Procedures",
        "doc": "TS_38.322",
        "text": "The RLC layer operates in three modes: transparent mode (TM), unacknowledged mode (UM), and acknowledged mode (AM). The RLC TM is used for broadcast control channels. The RLC UM is used for voice and video traffic. The RLC AM is used for data traffic requiring reliable delivery. AM RLC supports ARQ for error correction, segmentation, and concatenation."
    },
    {
        "section_id": "5.5",
        "title": "MAC Procedures",
        "doc": "TS_38.321",
        "text": "The MAC layer handles multiplexing and demultiplexing of logical channels, scheduling, HARQ, random access, and DRX. The MAC entity manages the mapping between logical channels and transport channels. HARQ provides fast error correction through physical layer retransmissions. DRX allows the UE to save power by monitoring PDCCH only during active periods."
    },
    # Physical Layer
    {
        "section_id": "5.1",
        "title": "Physical Layer Overview",
        "doc": "TS_38.201",
        "text": "The physical layer provides data transport services to higher layers through physical channels. The physical layer handles coding, modulation, layer mapping, precoding, and resource element mapping. NR supports OFDM with cyclic prefix for both downlink and uplink. The subcarrier spacing can be 15, 30, 60, 120, or 240 kHz."
    },
    {
        "section_id": "5.1.3",
        "title": "Numerology",
        "doc": "TS_38.211",
        "text": "NR supports multiple numerologies with subcarrier spacing of 15, 30, 60, 120, or 240 kHz. The numerology is indicated by the parameter mu (mu). The slot duration depends on the subcarrier spacing: 1 ms for 15 kHz, 0.5 ms for 30 kHz, 0.25 ms for 60 kHz, 0.125 ms for 120 kHz. The number of OFDM symbols per slot is always 14."
    },
    {
        "section_id": "5.2.1",
        "title": "Physical Channels",
        "doc": "TS_38.211",
        "text": "The downlink physical channels are PDSCH (Physical Downlink Shared Channel), PDCCH (Physical Downlink Control Channel), and PBCH (Physical Broadcast Channel). The uplink physical channels are PUSCH (Physical Uplink Shared Channel), PUCCH (Physical Uplink Control Channel), and PRACH (Physical Random Access Channel). The reference signals include DM-RS, PTRS, CSI-RS, and SRS."
    },
    # QoS
    {
        "section_id": "6.3",
        "title": "QoS Framework",
        "doc": "TS_23.501",
        "text": "The 5G QoS framework is based on QoS flows. Each QoS flow is identified by a QoS Flow Identifier (QFI). The QoS characteristics include 5QI (5G QoS Identifier), ARP (Allocation and Retention Priority), and flow bit rates. The QoS model supports both GBR (Guaranteed Bit Rate) and non-GBR QoS flows. Reflective QoS is supported for uplink."
    },
    {
        "section_id": "6.3.2",
        "title": "5QI Values",
        "doc": "TS_23.501",
        "text": "The 5QI scalar is used to refer to a set of QoS characteristics. Standardized 5QI values include: 1 (conversational voice, GBR), 2 (conversational video, GBR), 3 (real-time gaming, GBR), 4 (non-conversational video, GBR), 5 (IMS signaling, non-GBR), 6 (video buffering, non-GBR), 7 (voice/video/gaming, non-GBR), 8 (video streaming, non-GBR), 9 (default, non-GBR). Each 5QI value maps to specific packet delay budget and packet error rate."
    },
    # Network Architecture
    {
        "section_id": "4.2",
        "title": "Network Architecture",
        "doc": "TS_23.501",
        "text": "The 5G system architecture consists of the UE, the RAN (Radio Access Network), and the 5GC (5G Core Network). The RAN connects to the 5GC via the NG interface. The 5GC uses a service-based architecture with network functions including AMF (Access and Mobility Management Function), SMF (Session Management Function), UPF (User Plane Function), PCF (Policy Control Function), UDM (Unified Data Management), and AUSF (Authentication Server Function)."
    },
    {
        "section_id": "4.2.3",
        "title": "Service-Based Architecture",
        "doc": "TS_23.501",
        "text": "The 5GC uses a service-based architecture where each network function exposes services to other authorized NFs. The NRF (Network Repository Function) provides service discovery. The SCP (Service Communication Proxy) enables indirect communication. The SBI (Service Based Interface) uses HTTP/2 with JSON for inter-NF communication."
    },
    # O-RAN
    {
        "section_id": "1.1",
        "title": "O-RAN Architecture Overview",
        "doc": "O-RAN.WG1",
        "text": "The O-RAN architecture introduces open and intelligent RAN. The key components include the O-RAN CU (Centralized Unit), O-RAN DU (Distributed Unit), O-RAN RU (Radio Unit), the Near-RT RIC (RAN Intelligent Controller), the Non-RT RIC, and the SMO (Service Management and Orchestration). The Near-RT RIC hosts xApps for near-real-time control. The Non-RT RIC hosts rApps for non-real-time optimization."
    },
    {
        "section_id": "1.2",
        "title": "O-RAN Interfaces",
        "doc": "O-RAN.WG1",
        "text": "O-RAN defines several key interfaces: A1 interface between Non-RT RIC and Near-RT RIC for policy and ML model management. E2 interface between Near-RT RIC and CU/DU for near-real-time control. O1 interface between SMO and O-RAN managed elements for configuration and fault management. O2 interface between SMO and O-Cloud for cloud resource management. Open Fronthaul interface between O-DU and O-RU."
    },
    {
        "section_id": "1.3",
        "title": "O-RAN RIC and xApps",
        "doc": "O-RAN.WG1",
        "text": "The Near-RT RIC is a logical function that hosts xApps for near-real-time control and optimization of RAN elements. xApps can perform functions like traffic steering, QoS optimization, interference management, and load balancing. The E2 interface provides KPM (Key Performance Metrics) and RC (RAN Control) services. xApps subscribe to E2 notifications and send control messages via E2."
    },
    {
        "section_id": "1.4",
        "title": "O-RAN Alarm Management",
        "doc": "O-RAN.WG10",
        "text": "O-RAN alarm management follows the O1 interface specification. Alarms are categorized by severity: critical, major, minor, and warning. Each alarm has a probable cause, specific problem, and proposed repair action. Alarm correlation rules help identify root causes when multiple alarms occur simultaneously. The SMO collects alarms from all O-RAN managed elements and provides a unified view."
    },
    {
        "section_id": "1.5",
        "title": "O-RAN Performance Management",
        "doc": "O-RAN.WG10",
        "text": "O-RAN performance management uses PM (Performance Management) counters collected via the O1 interface. Key metrics include: DL/UL throughput, latency, PRB (Physical Resource Block) utilization, RACH success rate, handover success rate, and user count. PM data is collected at configurable intervals and can be streamed to the Non-RT RIC or SMO for analysis."
    },
]


def build_production_index():
    """Build production FAISS index from comprehensive knowledge base."""
    import sys
    sys.path.insert(0, '.')

    from src.teleagent_rag.ingestion.embedder import Embedder
    from src.teleagent_rag.ingestion.indexer import VectorStore

    print("="*60)
    print("  TeleAgent-RAG — Production Index Builder")
    print("="*60)

    # Add metadata
    for item in KNOWLEDGE_BASE:
        item['level'] = 'section'
        item['length'] = len(item['text'])

    print(f"[*] Knowledge base: {len(KNOWLEDGE_BASE)} sections")
    docs = set(item['doc'] for item in KNOWLEDGE_BASE)
    print(f"[*] Documents: {', '.join(docs)}")

    # Embed
    print("[*] Loading embedding model...")
    embedder = Embedder()

    print("[*] Embedding knowledge base...")
    texts = [item['text'] for item in KNOWLEDGE_BASE]
    embeddings = embedder.embed(texts)
    print(f"  Embeddings shape: {embeddings.shape}")

    # Build index
    print("[*] Building FAISS index...")
    os.makedirs('data/faiss_indexes', exist_ok=True)
    store = VectorStore(
        'data/faiss_indexes/main.index',
        'data/faiss_indexes/main_meta.json'
    )
    store.build(embeddings, KNOWLEDGE_BASE)
    print(f"  Index built with {store.index.ntotal} vectors")

    # Verify with test queries
    print("\n[*] Verification — test retrieval:")
    test_queries = [
        "What is RRC Reconfiguration?",
        "How does handover work?",
        "What is O-RAN architecture?",
        "Explain 5G QoS framework",
    ]

    for q in test_queries:
        results = store.search(embedder.embed_query(q), k=2)
        top = results[0]
        print(f"  Q: {q}")
        print(f"  A: [{top['section_id']}] {top['title']} (dist: {top['distance']:.4f})")

    print(f"\n{'='*60}")
    print(f"  Production index built: {len(KNOWLEDGE_BASE)} sections")
    print(f"{'='*60}")


if __name__ == "__main__":
    build_production_index()
