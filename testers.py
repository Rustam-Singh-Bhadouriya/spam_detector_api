from Model.spam_detector import predict

while True:
    Text  = input("Enter Text: ")
    if Text.lower() == 'exit':
        print("Thanks For Using!")
        break
    pred = predict([Text])
    print(pred)
    if pred[0] == 1:
        print("This is Spam!")
    else:
        print("This is not Spam")

