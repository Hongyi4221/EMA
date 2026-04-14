import json
from typing import Dict, List, Optional, Union
from dataclasses import dataclass
from pathlib import Path
import nltk
from path_loader import load_path_config

# Download required NLTK data
nltk.data.path = load_path_config('load_dateset.py', 'NLTK_DATA_PATH', default=['path/need/be/set/in/hardcoded_paths.yaml'])

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('wordnet')
    print("Find nltk success")
except LookupError:
    print("Not Find , please check NLTK ,or now downloading")
    nltk.download('punkt')
    nltk.download('wordnet')

# variable

@dataclass
class QA:
    question: str
    answer: Optional[str]
    evidence: List[str]
    category: Optional[int] = None
    adversarial_answer: Optional[str] = None
    qa_id: Optional[str] = None

    @property
    def final_answer(self) -> Optional[str]:
        if self.category == 5:
            return self.adversarial_answer
        return self.answer


@dataclass
class Turn:
    speaker: str
    dia_id: str
    text: str


@dataclass
class Session:
    session_id: int
    date_time: Optional[str]
    turns: List[Turn]


@dataclass
class Conversation:
    speaker_a: str
    speaker_b: str
    sessions: Dict[int, Session]


@dataclass
class EventSummary:
    events: Dict[str, Dict[str, List[str]]]


@dataclass
class Observation:
    observations: Dict[str, Dict[str, List[List[str]]]]


@dataclass
class LoCoMoSample:
    sample_id: str
    qa: List[QA]
    conversation: Conversation
    event_summary: EventSummary
    observation: Observation
    session_summary: Dict[str, str]


def parse_session(session_data: List[dict], session_id: int, date_time: str) -> Session:
    turns: List[Turn] = []
    for turn in session_data:
        text = turn.get("text", "")
        if "img_url" in turn and "blip_caption" in turn:
            caption_text = f"[Image: {turn['blip_caption']}]"
            if text:
                text = f"{caption_text} {text}"
            else:
                text = caption_text
        turns.append(Turn(
            speaker=turn.get("speaker", ""),
            dia_id=str(turn.get("dia_id", "")),
            text=text
        ))
    return Session(session_id=session_id, date_time=str(date_time) if date_time else None, turns=turns)


def parse_conversation(conv_data: dict) -> Conversation:
    sessions: Dict[int, Session] = {}
    for key, value in conv_data.items():
        if key.startswith("session_") and isinstance(value, list):
            session_id = int(key.split("_")[1])
            date_time = conv_data.get(f"{key}_date_time")
            session = parse_session(value, session_id, date_time)
            if session.turns:
                sessions[session_id] = session
    return Conversation(
        speaker_a=conv_data.get("speaker_a", ""),
        speaker_b=conv_data.get("speaker_b", ""),
        sessions=sessions
    )


def load_locomo_dataset(file_path: Union[str, Path]) -> List[LoCoMoSample]:
    if isinstance(file_path, str):
        file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples: List[LoCoMoSample] = []
    total_qa = 0
    total_image_qa = 0
    qa_counts_per_sample: List[int] = []

    for sample_idx, sample in enumerate(data):
        try:
            qa_list: List[QA] = []
            sample_qa_count = 0
            sample_image_qa_count = 0

            image_turn_ids = set()
            for session in sample.get("conversation", {}).values():
                if isinstance(session, list):
                    for turn in session:
                        if "img_url" in turn or "blip_caption" in turn:
                            image_turn_ids.add(str(turn.get("dia_id", "")))

            for qa_idx, qa in enumerate(sample.get("qa", [])):
                try:
                    has_image_evidence = False
                    for evidence_id in qa.get("evidence", []):
                        if ":" not in evidence_id:
                            continue
                        turn_id = str(evidence_id.split(":")[1])
                        
                        for img_id in image_turn_ids:
                            if img_id.endswith(turn_id):
                                has_image_evidence = True
                                break
                        if has_image_evidence:
                            break

                    if has_image_evidence:
                        sample_image_qa_count += 1

                    ans_val = qa.get("answer")
                    ans_str = str(ans_val) if ans_val is not None and not isinstance(ans_val, str) else ans_val

                    adv_ans = None
                    if qa.get("category") == 5:
                        adv_ans = ans_str
                        if adv_ans is None:
                            adv_ans = "Not mentioned in the conversation"

                    qa_obj = QA(
                        question=qa.get("question", ""),
                        answer=ans_str,
                        evidence=qa.get("evidence", []),
                        category=qa.get("category"),
                        adversarial_answer=adv_ans,
                        qa_id=qa.get("question_ID")
                    )
                    qa_list.append(qa_obj)
                    sample_qa_count += 1

                except KeyError as e:
                    print(f"Error in sample {sample_idx}, QA pair {qa_idx}:")
                    print(f"QA data: {qa}")
                    raise e
                except Exception as e:
                    print(f"Unexpected error in sample {sample_idx}, QA pair {qa_idx}:")
                    print(f"QA data: {qa}")
                    raise e

            conversation = parse_conversation(sample.get("conversation", {}))
            event_summary = EventSummary(events=sample.get("event_summary", {}))
            observation = Observation(observations=sample.get("observation", {}))
            session_summary = sample.get("session_summary", {})

            sample_obj = LoCoMoSample(
                sample_id=str(sample.get("sample_id", sample_idx)),
                qa=qa_list,
                conversation=conversation,
                event_summary=event_summary,
                observation=observation,
                session_summary=session_summary
            )
            samples.append(sample_obj)

            total_qa += sample_qa_count
            total_image_qa += sample_image_qa_count
            qa_counts_per_sample.append(sample_qa_count)

            print(f"\nSample {sample_idx}:")
            print(f"  Total QAs: {sample_qa_count}")
            print(f"  QAs with image evidence: {sample_image_qa_count}")

        except Exception as e:
            print(f"Error processing sample {sample_idx}:")
            print(str(e))
            raise e

    print("\nOverall Statistics:")
    print(f"Total QAs: {total_qa}")
    print(f"Total QAs with image evidence: {total_image_qa}")
    print(f"Average QAs per sample: {total_qa / len(samples):.2f}")
    print(f"Min QAs in a sample: {min(qa_counts_per_sample) if qa_counts_per_sample else 0}")
    print(f"Max QAs in a sample: {max(qa_counts_per_sample) if qa_counts_per_sample else 0}")

    return samples


def get_dataset_statistics(samples: List[LoCoMoSample]) -> Dict:
    stats = {
        "num_samples": len(samples),
        "total_qa_pairs": sum(len(sample.qa) for sample in samples),
        "total_sessions": sum(len(sample.conversation.sessions) for sample in samples),
        "total_turns": sum(
            sum(len(session.turns) for session in sample.conversation.sessions.values())
            for sample in samples
        ),
        "qa_with_adversarial": sum(
            sum(1 for qa in sample.qa if qa.adversarial_answer is not None)
            for sample in samples
        )
    }
    return stats


if __name__ == "__main__":
    dataset_path = load_path_config('load_dateset.py', 'TEST_DATA', default='path/need/be/set/in/hardcoded_paths.yaml')
    try:
        print(f"Loading dataset from: {dataset_path}")
        samples = load_locomo_dataset(dataset_path)
        for sample_idx, sample in enumerate(samples):
            print(f"\nSample {sample_idx}:")
            for _, turns in sample.conversation.sessions.items():
                for turn in turns.turns:
                    print(turn)
                    break
    except Exception as e:
        print(f"Error loading dataset: {e}")
        raise
