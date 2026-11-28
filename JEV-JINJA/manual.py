def build_prompt(examples, ticket):
    prompt = """
You are a customer support classifier.

Classify the ticket as one of:
- Billing
- Technical
- Account

Here are some examples:

"""

    for example in examples:
        prompt += f"""
Customer: {example["text"]}
Category: {example["category"]}

"""

    prompt += f"""
Now classify this ticket:

Customer: {ticket}

Category:
"""

    return prompt