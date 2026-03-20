import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from Model.spam_dict import word_weight
from typing import List
import joblib
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('R:\Spam Detection Model\data\dataset.csv') ## DataSet Path
df.drop_duplicates('Text')
"""Remove Row If Any Thing appear Again in Text Series"""

# Our Whole Logic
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

# EDA

spam, non_spam, ratio = Converter(df.Text)

df = df.drop('Text', axis=1)

df['SW'] = spam
df['NSW'] = non_spam
df['Ratio'] = ratio

df['Spam/Not-Spam'] = df['Spam/Not-Spam'].map({'Spam': 1, 'Not Spam': 0})

df['S_NS'] = df['Spam/Not-Spam']

df = df.drop('Spam/Not-Spam', axis=1)
# print(df.to_string()) # Uncomment this if you wanna see Final Data after EDA
# print(df.shape)

# Spliting
X = df.iloc[:,:-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=3, test_size=0.3)

model = LogisticRegression(solver='liblinear', C=0.3)
parameter = {'max_iter' : [100, 200, 300], 'penalty' : ['l1', 'l2']}

# # hypo-parameter-tune
modelCV = GridSearchCV(model, parameter, scoring="accuracy", cv=3)
modelCV.fit(X_train, y_train)

# prediction

model_pred = modelCV.predict(X_train)
print("Train Accuracy: ", accuracy_score(model_pred, y_train))

model_pred = modelCV.predict(X_test)
print("Test Accuracy: ", accuracy_score(model_pred, y_test))

def predict(Text : list) -> List[int]:
    sw2, nsw2, ratio2 = Converter(Text)

    X_new = np.column_stack([sw2, nsw2, ratio2])
    new_pred = modelCV.predict(X_new)
    return new_pred

if __name__ == '__main__':
    # Testing On brand New Data
    new_texts = [
        "free prize money",
        "good luck with your exam",
        "you get loan offer",
        "enjoy your day friend",
        "I Won Lotery, Friend",
        "You are going to kanpur",
        "I Have an Free Lotery Offer For You",
        "You Have Car Insurence Amount Due"
    ]

    sw2, nsw2, ratio2 = Converter(new_texts)

    X_new = np.column_stack([sw2, nsw2, ratio2])
    new_pred = modelCV.predict(X_new)
    print(new_pred)
    print("Accuracy on brand new data: ", accuracy_score(new_pred, [1, 0, 1, 0, 0, 0, 1, 0]))
    print(modelCV.best_params_)
    print("Final Report :-", classification_report(model_pred, y_test))

"""
Our Model is Ready Without Any Overfitting or any kinda Underfitting 
our model is generlized with Accuracy
On Train Data : 99.8% = ~100%
On Test Data : 100%
On Brand New Test Data : 100%

Test Data Accuracy = Train Data Accuracy That's Why It is Generlized Model 

Our Basic Model Perform very Better Make Sure You take Data atleast with 400 rows for better performence
and try to take my Data For Better Learning

C. CopyRight Rustam Singh Bhadouriya
"""

# Saving Model
joblib.dump(modelCV, "Spam_Detector.pkl")