import tkinter as tk
import nltk 
from  newspaper import  Article
from  textblob import TextBlob

print("sup")

nltk.download("punkt")

url = "https://www.dawn.com/news/1945779/pakistan-wavers-after-gaza-deal-draft-changed"

article = Article(url)

article.download()
article.parse()

article.nlp()

print(f'Title: {article.title}')
print(f'Authors: {article.authors}')
print(f'Publication date: {article.publish_date}')
print(f'summary: {article.summary}')

#sentimant analysis

analysis = TextBlob("i am suffering")
print(analysis.polarity)
print(f'sentiment: {'positve' if analysis.polarity > 0 else 'negative' if analysis.polarity < 0 else 'neutral' }')

 