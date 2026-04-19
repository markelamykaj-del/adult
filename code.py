#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('adult.csv')

print("Shape:", df.shape)
print(df.head())
print(df.dtypes)
print(df.isnull().sum())
print(df.describe())

print(df['sex'].value_counts())
print((df['sex'].value_counts()/len(df))*100)

print(df['race'].value_counts())
print((df['race'].value_counts()/len(df))*100)

bins = [0,25,35,45,55,65,100]
labels = ['<25','25-35','35-45','45-55','55-65','65+']
df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels)

print(df['age_group'].value_counts())
print((df['age_group'].value_counts()/len(df))*100)

plt.figure(figsize=(8,5))
df['sex'].value_counts().plot(kind='bar')
plt.title('Gender Count')
plt.show()

plt.figure(figsize=(10,5))
df['race'].value_counts().plot(kind='bar')
plt.title('Race Count')
plt.show()

plt.figure(figsize=(10,5))
df['age_group'].value_counts().sort_index().plot(kind='bar')
plt.title('Age Group Count')
plt.show()

gender_income = df.groupby(['sex','income']).size().unstack()
gender_income.plot(kind='bar')
plt.title('Income by Gender')
plt.show()

race_income = df.groupby(['race','income']).size().unstack()
race_income.plot(kind='bar')
plt.title('Income by Race')
plt.show()

age_income = df.groupby(['age_group','income']).size().unstack()
age_income.plot(kind='bar')
plt.title('Income by Age')
plt.show()

sns.heatmap(df.select_dtypes(include=['int64','float64']).corr(), annot=True)
plt.show()

df_model = df.replace('?', np.nan).dropna()

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in df_model.columns:
    if df_model[col].dtype == 'object':
        df_model[col] = le.fit_transform(df_model[col])

from sklearn.model_selection import train_test_split
X = df_model.drop(['income','age_group'], axis=1)
y = df_model['income']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

lr = LogisticRegression(max_iter=10000)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

dt = DecisionTreeClassifier(max_depth=5)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

print("LR:", accuracy_score(y_test,y_pred_lr))
print(classification_report(y_test,y_pred_lr))

print("DT:", accuracy_score(y_test,y_pred_dt))
print(classification_report(y_test,y_pred_dt))

X_test_df = X_test.copy()
X_test_df['actual'] = y_test.values
X_test_df['pred_lr'] = y_pred_lr
X_test_df['pred_dt'] = y_pred_dt

for g in X_test_df['sex'].unique():
    m = X_test_df['sex']==g
    print(g,
          accuracy_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr']),
          precision_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0),
          recall_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0),
          f1_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0))

for r in X_test_df['race'].unique():
    m = X_test_df['race']==r
    print(r,
          precision_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0),
          recall_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0))

X_test_df['age_group'] = pd.cut(X_test_df['age'], bins=bins, labels=labels)

for a in labels:
    m = X_test_df['age_group']==a
    if len(X_test_df[m])>0:
        print(a,
              precision_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0),
              recall_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0))

weights = np.ones(len(X_train))
weights[X_train['sex']==0]*=2

rc = X_train['race'].value_counts()
minor = rc[rc<rc.mean()].index
for r in minor:
    weights[X_train['race']==r]*=2

weights[X_train['age']>60]*=1.5
weights = weights/weights.mean()

lr_fair = LogisticRegression(max_iter=10000)
lr_fair.fit(X_train_scaled,y_train,sample_weight=weights)
y_pred_lr_fair = lr_fair.predict(X_test_scaled)

dt_fair = DecisionTreeClassifier(max_depth=5)
dt_fair.fit(X_train,y_train,sample_weight=weights)
y_pred_dt_fair = dt_fair.predict(X_test)

X_test_df['pred_lr_fair']=y_pred_lr_fair
X_test_df['pred_dt_fair']=y_pred_dt_fair

for g in X_test_df['sex'].unique():
    m = X_test_df['sex']==g
    print(g,
          f1_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr'],zero_division=0),
          f1_score(X_test_df[m]['actual'],X_test_df[m]['pred_lr_fair'],zero_division=0))

print("Final Comparison")
print(accuracy_score(y_test,y_pred_lr))
print(accuracy_score(y_test,y_pred_lr_fair))
print(accuracy_score(y_test,y_pred_dt))
print(accuracy_score(y_test,y_pred_dt_fair))
