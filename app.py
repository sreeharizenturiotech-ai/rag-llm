from rag import rag_answer

while True:
    q = input("\n❓ Ask a question (or exit): ")
    if q.lower() in ["exit", "quit"]:
        break
    print("\n🤖", rag_answer(q))
