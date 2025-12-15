# Завдання 1
# Прочитайте файл data\lesson9\return_policy.txt
# напишіть простий чат бот для відповідей на питання
# користувачів стосовно повернення товару. Діалог завершується
# коли користувач вводить порожній рядок.
# Передавайте усю історію спілкування у форматі:
# Instruction: ….
# Human: massage1
# AI: message2
# Human: massage3
# AI: message4
# Human: massage5
# AI:
import os
from pathlib import Path

import dotenv
from langchain_google_genai import GoogleGenerativeAI


def load_return_policy_text(file_path: str | os.PathLike) -> str:
    """Read return policy text from a file (UTF-8)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не знайдено: {path.resolve()}")
    return path.read_text(encoding="utf-8").strip()


def build_instruction(policy_text: str) -> str:
    """Create the system instruction for the chatbot based on the policy."""
    return (
        "Instruction: Ти ввічливий чат-бот служби підтримки магазину. "
        "Відповідай ТІЛЬКИ на основі правил повернення з тексту нижче. "
        "Якщо у правилах немає точної відповіді — так і скажи та попроси уточнення. "
        "Відповідай українською, коротко і по суті.\n\n"
        f"Правила повернення (джерело):\n{policy_text}"
    )


def create_llm() -> GoogleGenerativeAI:
    """Initialize Gemini LLM using API key from .env / environment."""
    dotenv.load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Не знайдено змінну середовища GEMINI_API_KEY. "
            "Додай її у файл .env або у змінні середовища."
        )

    return GoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        api_key=api_key,
        temperature=1,
        top_k=10,
        top_p=0.8,
    )


def chat_loop(llm: GoogleGenerativeAI, policy_text: str) -> None:
    """Run interactive chat; ends when user enters an empty line."""
    history = build_instruction(policy_text)

    while True:
        user_input = input("Ваше питання (Enter щоб вийти): ").strip()
        if user_input == "":
            break

        history += f"\nHuman: {user_input}\nAI:"

        response = llm.invoke(history)
        response_text = str(response).strip()

        history += f" {response_text}"
        print(response_text)


if __name__ == "__main__":
    policy_path = Path(__file__).resolve().parent / "return_policy.txt"

    policy = load_return_policy_text(policy_path)
    model = create_llm()
    chat_loop(model, policy)