def faithfulness(answer, context):
    if answer.lower() in context.lower():
        return 2
    elif any(word in context.lower() for word in answer.split()):
        return 1
    return 0


def relevance(answer, query):
    return int(any(word in answer.lower() for word in query.lower().split()))