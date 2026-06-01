import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import sheryanalysis as sh


import warnings
warnings.filterwarnings('ignore')


df=pd.read_csv('heart.csv')
print(df.head())
sh.analyze(df)

# EDA

print(df.columns)
print(df.shape)
print(df.info())
print(df.describe())

print(df.duplicated().sum())

print(df['HeartDisease'].value_counts().plot(kind='bar'))
plt.show()

print(df.isnull().sum())

def plotting(var,num):
    plt.subplot(2,2,num)
    sns.histplot(df[var],kde=True)

plotting('Age',1)
plotting('RestingBP',2)
plotting('Cholesterol',3)
plotting('MaxHR',4)
plt.tight_layout()
plt.show()


print(df['Cholesterol'].value_counts())

ch_mean=df.loc[df['Cholesterol']!=0,'Cholesterol'].mean()
print(ch_mean)

df['Cholesterol']=df['Cholesterol'].replace(0,ch_mean)
df['Cholesterol']=df['Cholesterol'].round(2)


df['restingBP']=df['RestingBP'].replace(0,df['RestingBP'].mean())
df['RestingBP']=df['RestingBP'].round(2)


print(df['Cholesterol'].value_counts())
print(df['RestingBP'].value_counts())


sns.countplot(x=df['Sex'],hue=df['HeartDisease'])
plt.show()
sns.countplot(x=df['ChestPainType'],hue=df['HeartDisease'])
plt.show()
sns.countplot(x=df['FastingBS'],hue=df['HeartDisease'])
plt.show()
sns.boxplot(y=df['Cholesterol'],x=df['HeartDisease'])
plt.show()
sns.violinplot(y=df['Age'],x=df['HeartDisease'])
plt.show()

sns.heatmap(df.corr(numeric_only=True),annot=True)
plt.show()  

# data preprocessiong and cleaning


df_encode=pd.get_dummies(df,drop_first=True)
print(df_encode.head()) 

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()

numeric_cols=['Age','RestingBP','Cholesterol','MaxHR','Oldpeak']


df_encode[numeric_cols]=scaler.fit_transform(df_encode[numeric_cols])
print(df_encode.head())
df_encode =df_encode.astype(int)
print(df_encode.head())

df_encode.columns

from sklearn.model_selection import train_test_split   
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


x=df_encode.drop('HeartDisease',axis=1)
y=df_encode['HeartDisease']

x_train,x_test,y_train,y_test =train_test_split(x,y,test_size=0.20,random_state=42)  

X_train_scaled=scaler.fit_transform(x_train)
X_test_scaled=scaler.transform(x_test)


model={
    'Logistic Regression': LogisticRegression(),
    'SVM': SVC(kernel='rbf'),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(),
    'KNN': KNeighborsClassifier()

}

result=[]

for name,model in model.items():
    model.fit(X_train_scaled,y_train)
    y_pred=model.predict(X_test_scaled)
    acc=accuracy_score(y_test,y_pred)
    f1=f1_score(y_test,y_pred)
    result.append({'Model':name,'Accuracy':round(acc, 4),'F1 Score':round(f1, 4)})

print(pd.DataFrame(result))

import joblib
joblib.dump(model, 'KNN_heart.pkl')
joblib.dump(scaler,'scaler_heart.pkl')
joblib.dump(x.columns.tolist(),'columns_heart.pkl')













