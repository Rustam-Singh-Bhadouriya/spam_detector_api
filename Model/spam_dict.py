word_weight = {
    "money" : 2,
    "get" : 2,
    "lotery" : 2,
    "prize" : 2,
    "you" : 2,
    "free" : 2,
    "loan" : 2,
    "offer" : 2,
    "won" : 2,
}

# We Used Recall Metrics here TP/TP+FN
# We Tried to Optimize FN mean if something is spam then model predict not spam
# its fine but text is not spam and model predict spam then this is not fine
# bcz we can miss many mails as this!
# That's Why we used Recall Optimizer!