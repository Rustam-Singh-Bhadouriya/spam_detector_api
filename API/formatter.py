import numpy as np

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

def Converter(ds):
    spam_word = []
    non_spam_word = []

    for text in ds:
        sw = 0
        nsw = 0
        for items in text.split():
            if items.lower() in word_weight.keys():
                # sw += 1
                sw += word_weight[items.lower()]
            else:
                nsw += 1
        
        spam_word.append(sw)
        non_spam_word.append(nsw)
    
    return np.array(spam_word), np.array(non_spam_word), np.array(np.array(spam_word)/(np.array(non_spam_word) + 1))

def split_format(msg : list):
    sw2, nsw2, ratio2 = Converter(msg)
    X_new = np.column_stack([sw2, nsw2, ratio2])
    return X_new

if __name__ == '__main__':

    print(split_format(['Free Money', 'Help me', 'How are You']))
    data = split_format(['Free Money', 'Help me', 'How are You'])

    import joblib
    model = joblib.load(r"R:\Spam Detection Model\API\Spam_Detector.pkl")
    print(type(model.predict(data)))
    
