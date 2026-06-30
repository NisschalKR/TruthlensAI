#!/usr/bin/env python
# coding: utf-8

# In[1]:


# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session


# ![man-looking-online-coronavirus-updates_52683-49025.jpg](attachment:50672340-5192-4dbf-ade6-5ef32149aacd.jpg)

# # Summary🖋️
# Fake news refers to deliberately fabricated or misleading information presented as factual news. It often aims to deceive readers or viewers for various purposes, such as influencing opinions, spreading propaganda, or generating revenue through clicks. Detecting fake news is crucial in combating misinformation and maintaining the integrity of journalism and public discourse. Deep learning techniques, such as natural language processing and neural networks, can be effective in identifying patterns and features indicative of fake news, helping to automate the process of verification and fact-checking.

# # What you will find in this notebook📒-
# 1. Utilizing **LSTM (Long Short-Term Memory) RNN** for Fake News Detection.
# 2. Feature embedding is constructed before LSTM, facilitating data representation.
# 3. Preprocessing includes **stemming
# SnowballStemmer
# regex** using **stemming
# SnowballStemmer
# regex** and **stemming
# SnowballStemmer
# regex** cleaning.
# 4. One-hot encoding by **Keras** prepares textual data for LSTM input.
# 5. Adam optimizer and **binary_crossentropy** loss function are employed during model compilation.
# 6. Model performance evaluation includes **classification report and confusion matrix**.
# 7. Determination of the optimal **threshold value** for prediction refinement.

# # Let's Dive In🏊‍

# In[2]:


# importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from keras import Sequential
from keras.layers import Embedding, Dense, LSTM
from keras.preprocessing.text import one_hot
from keras.utils import pad_sequences
import nltk
from nltk.stem.snowball import SnowballStemmer
import regex as re
from nltk.tokenize import sent_tokenize
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')
from nltk.corpus import stopwords


# In[3]:


# download some packages
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

stop_words = stopwords.words('english')


# In[4]:


# datasets
df_fake = pd.read_csv("/kaggle/input/fake-news-detection-datasets/News _dataset/Fake.csv")
df_true = pd.read_csv("/kaggle/input/fake-news-detection-datasets/News _dataset/True.csv")


# In[5]:


df_true.head()


# In[6]:


df_fake.head()


# In[7]:


# label them seperately 
df_true['status'] = 0
df_fake['status'] = 1


# In[8]:


# merge and remove unnecessary columns
df = pd.concat([df_true,df_fake])
df.drop(['subject','text','date'],axis=1,inplace=True)


# * Since we are going to build model only based on the title feature, hence dropped text, date , subject

# In[9]:


# let's blend the smoothie
random_indexes = np.random.randint(0,len(df),len(df))
df = df.iloc[random_indexes].reset_index(drop=True)


# ## Text analysis

# In[10]:


pd.set_option('display.max_colwidth', 500)
random = np.random.randint(0,len(df),20)
df.iloc[random]


# * work needs to be done on data before feeding to neural network-
# 1. Remove punctuations eg ""
# 2. Convert uppercase to lowercase
# 3. No need to apply stemming, otherwise it will just shorten the word unnecessary
# 4. Apply lemmatization
# 5. Remove all the stopwords
# 6. Finally make vocabulary after completion of 5 steps

# In[11]:


# Null values
df.isnull().sum()


# In[12]:


# longest sentence length 
def longest_sentence_length(text):
  return len(text.split())

df['maximum_length'] = df['title'].apply(lambda x : longest_sentence_length(x))
print('longest sentence having length -')
max_length = max(df['maximum_length'].values)
print(max_length)


# In[13]:


# Text cleaning
text_cleaning = "\b0\S*|\b[^A-Za-z0-9]+"

def preprocess_filter(text, stem=False):
  text = re.sub(text_cleaning, " ",str(text.lower()).strip())
  tokens = []
  for token in text.split():
    if token not in stop_words:
      if stem:
        stemmer = SnowballStemmer(language='english')
        token = stemmer.stem(token)
      tokens.append(token)
  return " ".join(tokens)


# * The regular expression pattern removes non-alphanumeric characters and digits, enhancing text cleanliness for subsequent analysis.
# * Text preprocessing function standardizes text by converting it to lowercase, removing stop words, and optionally applying stemming, facilitating effective natural language processing.
# * Stemming simplifies words to their root forms, aiding in capturing underlying semantic meanings and improving search accuracy.
# * Removal of stop words reduces noise in text data, focusing on informative words and enhancing the quality of subsequent analysis.

# In[14]:


# Word embedding with pre padding 
def one_hot_encoded(text,vocab_size=5000,max_length = 40):
    hot_encoded = one_hot(text,vocab_size)
    return hot_encoded


# In[15]:


# word embedding pipeline
def word_embedding(text):
    preprocessed_text=preprocess_filter(text)
    return one_hot_encoded(preprocessed_text)


# In[16]:


# Creating NN Model
embedded_features = 40
model = Sequential()
model.add(Embedding(5000,embedded_features,input_length = max_length))
model.add(LSTM(100))
model.add(Dense(1,activation='sigmoid'))
model.compile(loss = 'binary_crossentropy',optimizer= 'adam',metrics = ['accuracy'])
print(model.summary())


# * The model utilizes a vocabulary size of 5000, reflecting the extensive nature of the dataset and the need to handle a wide range of words effectively.
# * By embedding input tokens into 40-dimensional vectors, the model captures nuanced semantic relationships, crucial for understanding the complex language patterns present in the dataset.
# * Leveraging an LSTM layer with 100 units, the model effectively learns from the extensive sequential data, ensuring it captures long-term dependencies and context effectively.
# * With a final dense layer employing a sigmoid activation function, the model delivers binary classification predictions, adeptly classifying the vast and varied dataset with accuracy.

# In[17]:


# One hot encoded title
one_hot_encoded_title =df['title'].apply(lambda x : word_embedding(x)).values


# In[18]:


# padding to make the size equal of the sequences
padded_encoded_title = pad_sequences(one_hot_encoded_title,maxlen=max_length,padding = 'pre')


# In[19]:


# Splitting 
X = padded_encoded_title
y = df['status'].values
y = np.array(y)

# shapes
print(X.shape)
print(y.shape)


# In[20]:


# shape and size
print('X shape {}'.format(X.shape))
print('y shape {}'.format(y.shape))


# In[21]:


# Splitting into training, testing
X_train,X_test,y_train,y_test = train_test_split(X,y, random_state = 42)

# Shape and size of train and test dataset
print('X train shape {}'.format(X_train.shape))
print('X test shape {}'.format(X_test.shape))
print('y train shape {}'.format(y_train.shape))
print('y test shape {}'.format(y_test.shape))


# In[22]:


# Model training
# training
model.fit(X_train,y_train,validation_data=(X_test,y_test),epochs=15,batch_size=64)


# ## Evaluation

# In[23]:


# setting threshold value 
def best_threshold_value(thresholds:list,X_test):
    accuracies = []
    for thresh in thresholds:
        ypred =model.predict(X_test)
        ypred = np.where(ypred> thresh,1,0)
        accuracies.append(accuracy_score(y_test,ypred))
    return pd.DataFrame({
        'Threshold': thresholds,
        'Accuracy' : accuracies
    })


# In[24]:


best_threshold_value([0.4,0.5,0.6,0.7,0.8,0.9], X_test)


# * Not much difference in accuray 
# * But the most suitable threshold value we have got is **0.4**

# In[25]:


# Predictino value at threshold 0.4
y_pred = model.predict(X_test)
y_pred = np.where(y_pred >0.4, 1, 0)


# In[26]:


# Confusion matrix
print('Confusion matrix')
print(confusion_matrix(y_pred,y_test))
print('----------------')
print('Classification report')
print(classification_report(y_pred,y_test))


# * The model performs well in both classes, with high precision, recall, and F1-score, suggesting robustness in classification.
# * There is no significant imbalance in performance between the two classes, as evidenced by similar metrics for both classes.
# * The model's overall performance is excellent, achieving high accuracy on the dataset.

# ## Predictions

# In[27]:


# input generator 
def prediction_input_processing(text):
    encoded = word_embedding(text)
    padded_encoded_title = pad_sequences([encoded],maxlen=max_length,padding = 'pre')
    output = model.predict(padded_encoded_title)
    output = np.where(0.4>output,1,0)
    if output[0][0] == 1:
        return 'Yes this News is fake'
    return 'No, It is not fake'   
    


# In[28]:


# predictions
prediction_input_processing('Americans are more concerned over Indians fake open source contribution')


# In[29]:


news = 'Trump Just Sent Michelle Obama a Bill She will Never Be able to pay in her lifetime'
prediction_input_processing(news)


# __________________________________________________________

# 

# ________________________________________________________________
