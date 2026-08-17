"""Fine-tune BGE-Large on 3GPP domain pairs for better telecom retrieval."""

import os
import re
import torch
import numpy as np
from typing import List, Tuple
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader


# 3GPP sample sections for creating training pairs
SAMPLE_3GPP_SECTIONS = {
    "5.3.5": {
        "title": "RRC Reconfiguration",
        "text": "The purpose of this procedure is to modify an RRC connection, e.g. to establish/modify/release radio bearers, to perform reconfiguration of MAC/PHY parameters, to add/modify/release SCells, to add/modify/release SCell groups, to configure/release DAPS, to configure/release conditional handover, to configure/release conditional PSCell change, to perform mobility from NR to E-UTRA, to setup/modify/release measurements, to add/modify/release reporting configurations, to modify the PDSCH/PUSCH/SPS configuration, to modify the configured uplink grant, to modify the PUCCH/PUSCH/SRS configuration, to release the PUCCH/PUSCH/SRS configuration, to modify the TCI state, to modify the QCL state."
    },
    "5.3.5.3a": {
        "title": "Conditional Reconfiguration",
        "text": "The conditional reconfiguration functionality is used to prepare RRC reconfiguration commands that are executed by the UE when one or more execution conditions are met. For conditional handover, the source gNB may provide the UE with conditional reconfiguration containing at least one target gNB. For conditional PSCell change, the source MN may provide the UE with conditional reconfiguration containing at least one candidate SN. The conditional reconfiguration includes one or more target gNBs or candidate SNs, and for each target gNB or candidate SN: the RRC reconfiguration to be applied and the execution condition(s)."
    },
    "5.3.5.4": {
        "title": "T304 expiry",
        "text": "Upon T304 expiry, the UE shall perform the actions upon going to RRC_IDLE as specified in 5.3.11.7, with release cause 'other'. T304 is started when the UE receives an RRCReconfiguration message including mobilityControlInfo. The timer is stopped when the UE successfully completes the random access procedure on the target PCell."
    },
    "5.3.11": {
        "title": "RRC Connection Release",
        "text": "The purpose of this procedure is to release the RRC connection including all radio bearers and all radio resources. The network initiates the RRC connection release procedure by transmitting an RRCRelease message. The UE shall, upon reception of the RRCRelease message, perform the actions upon going to RRC_IDLE as specified in 5.3.11.7."
    },
    "5.3.11.7": {
        "title": "Actions upon going to RRC_IDLE",
        "text": "The UE shall reset MAC, stop all timers that are running except T320, T325 and T330. If entering RRC_IDLE from RRC_CONNECTED, the UE shall release the stored UE radio access capability information or the equivalent SNPN specific UE radio access capability information, if any."
    },
    "6.2": {
        "title": "Random Access Procedure",
        "text": "The purpose of this procedure is initial access and RRC connection establishment, handover, scheduling request, RRC connection re-establishment, beam failure recovery, SI request, positioning. The random access procedure is performed as follows: the UE selects a SS/PBCH block or a CSI-RS, selects a RA preamble, transmits the RA preamble on the PRACH, monitors for a RA response, if the RA response is received the UE applies the received TA and transmits the scheduled message."
    },
    "6.2.2": {
        "title": "Random Access Preamble Selection",
        "text": "The UE shall select a RA preamble index from the RA preamble sequence. If the UE has a valid PDCCH order, the UE shall select the RA preamble index indicated in the PDCCH order. Otherwise, the UE shall select an RA preamble index from the group A or group B, depending on the path loss and the size of the MSG3 payload."
    },
    "6.2.3": {
        "title": "Random Access Response Window",
        "text": "The UE shall monitor the PDCCH for a Random Access Response identified by the RA-RNTI during the RA Response window. The RA Response window starts at the subframe that contains the end of the PRACH transmission plus three subframes and has a length of ra-ResponseWindowSize subframes."
    },
    "7.3": {
        "title": "Handover",
        "text": "The purpose of this procedure is to hand over the UE from a source gNB to a target gNB. The source gNB initiates the handover by sending an RRCReconfiguration message to the UE. The RRCReconfiguration message may include mobility control information, radio resource configuration, measurement configuration, and security configuration."
    },
    "7.3.1": {
        "title": "Handover Preparation",
        "text": "The source gNB sends a HandoverRequest message to the target gNB via the Xn interface. The HandoverRequest message includes the UE context information, the target cell ID, and the cause of the handover. The target gNB performs admission control and sends a HandoverRequestAcknowledge message back to the source gNB."
    },
    "8.3": {
        "title": "Beam Failure Recovery",
        "text": "The purpose of this procedure is to recover from beam failure. The UE shall initiate a Random Access procedure on the selected beam. If the Random Access procedure is successful, the UE declares the beam failure recovery as successful. Beam failure is detected when the UE receives a maximum number of consecutive beam failure instance indications from the lower layers."
    },
    "5.2": {
        "title": "PDCP Procedures",
        "text": "The PDCP layer is responsible for transfer of user plane and control plane data, header compression, integrity protection, and ciphering. The PDCP entity is associated with one or two RLC entities depending on the radio bearer. For split bearers, the PDCP entity is associated with two RLC entities, one for each leg of the split bearer."
    },
    "5.4": {
        "title": "RLC Procedures",
        "text": "The RLC layer operates in three modes: transparent mode (TM), unacknowledged mode (UM), and acknowledged mode (AM). The RLC TM is used for broadcast control channels. The RLC UM is used for voice and video traffic. The RLC AM is used for data traffic requiring reliable delivery."
    },
}


def create_training_pairs() -> List[InputExample]:
    """Create positive and negative pairs from 3GPP sections."""
    examples = []
    section_ids = list(SAMPLE_3GPP_SECTIONS.keys())

    # Positive pairs: sentences from same section are relevant
    for sec_id, sec_data in SAMPLE_3GPP_SECTIONS.items():
        sentences = [s.strip() for s in sec_data['text'].split('.') if len(s.strip()) > 20]
        if len(sentences) >= 2:
            # Pair first sentence with other sentences from same section
            for i in range(1, min(4, len(sentences))):
                examples.append(InputExample(
                    texts=[sentences[0], sentences[i]],
                    label=1.0
                ))

    # Hard negative pairs: sentences from different sections
    for i, sec_id_1 in enumerate(section_ids):
        for j, sec_id_2 in enumerate(section_ids):
            if i < j and sec_id_1.split('.')[0:2] != sec_id_2.split('.')[0:2]:
                # Different major sections = negative pair
                sent_1 = SAMPLE_3GPP_SECTIONS[sec_id_1]['text'].split('.')[0].strip()
                sent_2 = SAMPLE_3GPP_SECTIONS[sec_id_2]['text'].split('.')[0].strip()
                if len(sent_1) > 20 and len(sent_2) > 20:
                    examples.append(InputExample(
                        texts=[sent_1, sent_2],
                        label=0.0
                    ))

    return examples


def fine_tune_bge(model_name: str = "BAAI/bge-large-en-v1.5",
                  output_path: str = "data/models/bge-finetuned",
                  epochs: int = 3, batch_size: int = 8):
    """Fine-tune BGE on 3GPP domain pairs."""
    print("="*60)
    print("  TeleAgent-RAG — BGE-Large Fine-tuning")
    print("="*60)

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Device: {device.upper()}")
    print(f"[*] Loading {model_name}...")
    model = SentenceTransformer(model_name, device=device)

    # Create training pairs
    print("[*] Creating training pairs from 3GPP sections...")
    examples = create_training_pairs()
    print(f"  Total pairs: {len(examples)}")
    pos = sum(1 for e in examples if e.label > 0.5)
    neg = len(examples) - pos
    print(f"  Positive: {pos} | Negative: {neg}")

    # Create DataLoader
    train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)

    # Use MultipleNegativesRankingLoss for contrastive learning
    train_loss = losses.CosineSimilarityLoss(model)

    # Fine-tune
    print(f"\n[*] Fine-tuning for {epochs} epochs...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=10,
        show_progress_bar=True,
        output_path=output_path,
    )

    print(f"\n[*] Fine-tuned model saved to: {output_path}")

    # Verify: test retrieval improvement
    print("\n[*] Verification — testing retrieval quality:")
    test_model = SentenceTransformer(output_path, device=device)

    query = "What is the RRC reconfiguration procedure?"
    query_emb = test_model.encode([query], normalize_embeddings=True)

    section_texts = [s['text'][:200] for s in SAMPLE_3GPP_SECTIONS.values()]
    section_embs = test_model.encode(section_texts, normalize_embeddings=True)

    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity(query_emb, section_embs)[0]
    top_indices = np.argsort(sims)[::-1][:3]

    for idx in top_indices:
        sec_id = list(SAMPLE_3GPP_SECTIONS.keys())[idx]
        title = list(SAMPLE_3GPP_SECTIONS.values())[idx]['title']
        print(f"  [{sims[idx]:.4f}] {sec_id} - {title}")

    print(f"\n{'='*60}")
    print("  BGE fine-tuning complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    fine_tune_bge()
