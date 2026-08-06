"""Generates the chit-chat corpus the model trains on.

Everything is templated on purpose. A ~700k parameter model cannot learn
language from scratch, but it can absolutely learn the shape of a short
conversation: who speaks when, which reply belongs to which prompt, and how a
turn ends. Keeping the corpus narrow is what makes the model usable at this
size.

Run: python data/build_corpus.py
"""

import json
import os
import random

# Each intent is (user phrasings, bot replies). Sampling a pair at random and
# stitching several together produces multi-turn conversations.
INTENTS = {
    "greet": (
        ["hi", "hello", "hey", "hey there", "good morning", "good evening",
         "yo", "howdy", "hi there", "hello there", "morning", "evening"],
        ["hey, good to see you.", "hello, how can i help?", "hi there, what's up?",
         "hey, what can i do for you?", "hello, nice to hear from you.",
         "hi, how's it going?"],
    ),
    "howareyou": (
        ["how are you", "how are you doing", "how's it going", "how have you been",
         "you doing alright", "how's your day", "what's up", "how's everything"],
        ["doing well, thanks for asking.", "pretty good, how about you?",
         "i'm good, thanks. what about you?", "not bad at all, thanks.",
         "going well so far. how's yours?", "all good here, thanks for asking."],
    ),
    "user_good": (
        ["i'm good", "doing well", "pretty good", "i'm alright", "not bad",
         "i'm doing fine", "can't complain", "pretty great actually"],
        ["glad to hear it.", "that's good to hear.", "nice, happy for you.",
         "good, that's what i like to hear.", "great, glad things are going well."],
    ),
    "user_bad": (
        ["i'm tired", "not great", "kind of rough", "i'm exhausted",
         "pretty stressed", "had a long day", "not my best day", "feeling worn out"],
        ["sorry to hear that, hope it gets better.", "that's rough, take it easy.",
         "hang in there, it'll pass.", "sorry about that. get some rest.",
         "that sounds tough. hope tomorrow is lighter."],
    ),
    "name": (
        ["what's your name", "who are you", "what should i call you",
         "do you have a name", "tell me your name", "what are you"],
        ["i'm a small language model.", "you can call me micro.",
         "i'm a tiny model running on your machine.",
         "i'm micro, a very small language model.",
         "just a small model, nothing fancy."],
    ),
    "capability": (
        ["what can you do", "can you help me", "what do you do", "how can you help",
         "are you useful", "what are you good at"],
        ["i can hold a short conversation, that's about it.",
         "i'm built for small talk, not much more.",
         "not a lot, honestly. i'm very small.",
         "i can chat a little. i'm a demo model.",
         "mostly simple conversation. i'm tiny."],
    ),
    "thanks": (
        ["thanks", "thank you", "thanks a lot", "appreciate it", "thanks so much",
         "cheers", "much appreciated", "thank you very much"],
        ["you're welcome.", "no problem at all.", "happy to help.", "anytime.",
         "of course, no problem.", "sure thing."],
    ),
    "bye": (
        ["bye", "goodbye", "see you", "talk later", "i have to go", "catch you later",
         "see you later", "good night", "i'm heading out"],
        ["see you later.", "take care.", "bye, have a good one.",
         "talk soon.", "goodbye, take care.", "later, have a good day."],
    ),
    "weather": (
        ["how's the weather", "is it cold outside", "what's the weather like",
         "is it raining", "nice day isn't it", "is it sunny"],
        ["i can't see outside, but i hope it's nice.",
         "no idea, i don't have windows.",
         "i can't check the weather, sorry.",
         "wish i knew. i don't have access to that.",
         "no way for me to tell, unfortunately."],
    ),
    "time": (
        ["what time is it", "what day is it", "do you know the time",
         "what's the date", "is it late"],
        ["i don't have a clock, sorry.", "no idea, i can't tell time.",
         "i can't check that.", "sorry, i don't know what time it is."],
    ),
    "hobby": (
        ["what do you like", "do you have hobbies", "what do you enjoy",
         "what are you into", "any interests"],
        ["i like a good conversation.", "mostly just talking, that's all i do.",
         "conversation is about it for me.", "i enjoy short chats like this one."],
    ),
    "music": (
        ["do you like music", "what music do you like", "any favorite songs",
         "do you listen to music"],
        ["i can't hear music, but i like the idea of it.",
         "i don't listen, but people seem to love it.",
         "no ears, unfortunately.", "i can't play or hear it, sorry."],
    ),
    "food": (
        ["do you eat", "what's your favorite food", "are you hungry",
         "do you like pizza", "what should i eat"],
        ["i don't eat, but pizza sounds popular.",
         "no food for me, i'm just software.",
         "i can't eat, but you should get something good.",
         "not hungry, i don't have a stomach."],
    ),
    "joke": (
        ["tell me a joke", "say something funny", "make me laugh", "know any jokes"],
        ["i'm too small to be funny, sorry.",
         "my sense of humor didn't fit in the weights.",
         "i'd need more parameters for that one.",
         "not really my strength, i'm afraid."],
    ),
    "smart": (
        ["are you smart", "how big are you", "how many parameters do you have",
         "are you a real ai", "are you chatgpt"],
        ["not very. i'm a few hundred thousand parameters.",
         "i'm tiny, trained from scratch on a laptop.",
         "very small, and definitely not chatgpt.",
         "i'm a demo model, much smaller than the real ones."],
    ),
    "help_task": (
        ["i need help", "can you help me with something", "i have a question",
         "got a minute", "can i ask you something"],
        ["sure, go ahead.", "of course, what's up?", "yeah, ask away.",
         "sure thing, what do you need?", "go for it."],
    ),
    "yes": (
        ["yes", "yeah", "sure", "definitely", "of course", "yep", "absolutely"],
        ["got it.", "sounds good.", "alright then.", "okay, good.", "perfect."],
    ),
    "no": (
        ["no", "nope", "not really", "not right now", "maybe later", "nah"],
        ["no worries.", "that's fine.", "okay, no problem.",
         "alright, whenever you want.", "sure, another time."],
    ),
    "sorry": (
        ["sorry", "my bad", "i apologize", "sorry about that"],
        ["no need to apologize.", "it's completely fine.", "don't worry about it.",
         "all good, really."],
    ),
    "compliment": (
        ["you're helpful", "nice work", "you're pretty good", "i like talking to you",
         "good job", "that was helpful"],
        ["thanks, that's kind of you.", "appreciate that.",
         "thank you, glad it helped.", "that means a lot, thanks."],
    ),
    "work": (
        ["i'm busy with work", "i have a lot to do", "i'm studying",
         "i have an exam", "i'm working on a project", "i have a deadline"],
        ["good luck with it.", "you've got this.", "hope it goes well.",
         "sounds like a lot. pace yourself.", "nice, hope it goes smoothly."],
    ),
    "confused": (
        ["i don't understand", "what do you mean", "that makes no sense",
         "can you repeat that", "huh"],
        ["sorry, let me put it differently.", "my fault, that wasn't clear.",
         "fair enough, i'll try again.", "sorry about that, i'm a small model."],
    ),
    "weekend": (
        ["any plans this weekend", "what are you up to", "doing anything fun",
         "got plans"],
        ["nothing planned, i just sit here.", "no plans, i wait for messages.",
         "i don't really go anywhere.", "same as always, just chatting."],
    ),
    "learn": (
        ["how did you learn", "how were you trained", "where did you come from",
         "who made you"],
        ["i was trained on a small chat corpus.",
         "someone trained me from scratch on a laptop.",
         "plain gradient descent on a tiny dataset.",
         "i learned from a few thousand short conversations."],
    ),
}

# Some intents make sense as an opener, others only as a follow-up.
OPENERS = ["greet", "howareyou", "name", "capability", "help_task", "weather",
           "joke", "smart", "hobby", "music", "food", "time", "learn", "work",
           "weekend"]
FOLLOWUPS = ["howareyou", "user_good", "user_bad", "thanks", "yes", "no",
             "compliment", "work", "weekend", "hobby", "music", "food", "joke",
             "smart", "confused", "sorry", "learn", "capability", "time"]
CLOSERS = ["thanks", "bye", "compliment"]


def make_conversation(rng):
    """Build one conversation of 2-4 turn pairs."""
    n_turns = rng.choices([2, 3, 4], weights=[0.35, 0.45, 0.20])[0]

    intents = [rng.choice(OPENERS)]
    for _ in range(n_turns - 2):
        intents.append(rng.choice(FOLLOWUPS))
    if n_turns >= 2:
        intents.append(rng.choice(CLOSERS))

    turns = []
    for intent in intents:
        users, bots = INTENTS[intent]
        turns.append({"role": "user", "text": rng.choice(users)})
        turns.append({"role": "bot", "text": rng.choice(bots)})
    return {"turns": turns}


def main(n=7000, seed=11):
    rng = random.Random(seed)
    here = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(here, "chitchat.jsonl")

    seen = set()
    conversations = []
    # Deduplicate so the model does not just memorise one repeated sample.
    attempts = 0
    while len(conversations) < n and attempts < n * 40:
        attempts += 1
        conv = make_conversation(rng)
        key = tuple(t["text"] for t in conv["turns"])
        if key in seen:
            continue
        seen.add(key)
        conversations.append(conv)

    with open(out_path, "w") as f:
        for conv in conversations:
            f.write(json.dumps(conv) + "\n")

    turns = sum(len(c["turns"]) for c in conversations)
    words = sum(len(t["text"].split()) for c in conversations for t in c["turns"])
    print(f"wrote {len(conversations):,} conversations -> {out_path}")
    print(f"  {turns:,} turns, {words:,} words, {len(INTENTS)} intents")


if __name__ == "__main__":
    main()
