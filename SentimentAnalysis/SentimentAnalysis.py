from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from bs4 import BeautifulSoup
import re
import requests
import pandas as pd, numpy as np

# Instantiate Model
tokenizer = AutoTokenizer.from_pretrained('nlptown/bert-base-multilingual-uncased-sentiment')
model = AutoModelForSequenceClassification.from_pretrained('nlptown/bert-base-multilingual-uncased-sentiment')

# Encode Sentiment

# tokens = tokenizer.encode(text,return_tensors='pt')
# result = model(tokens)
# torch.argmax(result.logits) 

# Collect reviews
r = requests.get('https://www.yelp.com/biz/mejico-sydney-2')
soup = BeautifulSoup(r.text, 'html.parser')  # BeautifulSoup allows you to scrape just about anything.
regex = re.compile('.*comment.*')
results = soup.find_all('p',{'class':regex})
reviews = [result.text for result in results]

# Load reviews into DataFrame
df = pd.DataFrame(np.array(reviews), columns=['reviews'])

def sentiment_score(review):
    tokens = tokenizer(review,padding = 'max_length',return_tensors = 'pt',turncation = True, max_length= 512)
    result = model(**tokens)
    return int(torch.argmax(result.logits)+1)

df['sentiment'] = df['reviews'].astype(str).apply(lambda x: sentiment_score(x[:512]))
df.to_csv("sentiment_dataset.csv",index=False)
print("Dataset successfully saved!!!")