import requests as rq

data = {
    'msg' : ['Free Money', 'Help me', 'How are You']
}

url = 'http://127.0.0.1:67/predict'

res = rq.post(url, json=data)

print(res.json())