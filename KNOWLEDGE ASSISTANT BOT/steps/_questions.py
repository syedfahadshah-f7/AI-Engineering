"""
Shared test questions, with the answer location we EXPECT.

Having the expected file/section written down lets the scripts judge
relevance automatically instead of us eyeballing it.
"""

# (question, expected file, expected section)
RETRIEVAL_TESTS = [
    ("What time do you close on Friday?",                   "hours_access.txt", "WHEN WE ARE OPEN"),
    ("Do you have oat milk?",                               "allergens.txt",    "WITHOUT MILK"),
    ("Can I bring my dog?",                                 "faq.txt",          "ANIMALS"),
    ("Is there wifi and what is the password?",             "faq.txt",          "IS THERE WIRELESS INTERNET?"),
    ("How much is a flat white?",                           "menu_drinks.txt",  "ESPRESSO BAR"),
    ("Are the almond croissants safe for a nut allergy?",   "allergens.txt",    "NUTS"),
    ("Where can I leave my car?",                           "hours_access.txt", "PARKING AND BICYCLES"),
    ("What are staff supposed to wear?",                    "staff_handbook.txt", "WHAT TO WEAR"),
    ("Is there anything I can eat if I avoid gluten?",      "allergens.txt",    "WITHOUT WHEAT"),
    ("Where can I plug in my laptop?",                      "faq.txt",          "POWER OUTLETS"),
]

# Questions for the LLM + RAG demo (Part C), one per café topic.
RAG_QUESTIONS = [
    "What time do you close on Saturday?",                   # hours
    "How much does a mocha cost?",                           # drinks menu / prices
    "I'm vegan. What food can I order?",                     # allergy / dietary
    "Can I work on my laptop there for a few hours?",        # FAQ / policy
    "How do I get to the café from the station?",            # directions
    "Who founded the café?",                                 # story
]

# Not in any document - the assistant should say it does not know.
UNANSWERABLE = "Do you have live music on Friday nights, and how much is the cover charge?"

# The Part D challenge request.
CHALLENGE = ("I'm planning to visit the café with my cat. Can I sit outside, what food "
             "options are available, and are there any allergy considerations I should know about?")
