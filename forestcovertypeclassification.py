# **Forest Cover Type Classification**
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score,precision_score,recall_score,f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

"""### Data Loading"""

File_path = "/content/covtype.data"

columns = [
    'Elevation','Aspect','Slope','Horizontal_Distance_To_Hydrology',
    'Vertical_Distance_To_Hydrology','Horizontal_Distance_To_Roadways',
    'Hillshade_9am','Hillshade_Noon','Hillshade_3pm',
    'Horizontal_Distance_To_Fire_Points',
    'Wilderness_Area1','Wilderness_Area2','Wilderness_Area3','Wilderness_Area4'
] + ['Soil_Type'+str(i) for i in range(1,41)] + ['Cover_Type']

df = pd.read_csv(File_path,names=columns)

df.head()

df.tail()

"""### Data Cleaning"""

df.isnull().sum()

df.drop_duplicates()

df.info()

df.describe()

df['Cover_Type'].value_counts()

df.dropna(subset=['Cover_Type'], inplace=True)
X = df.drop('Cover_Type',axis=1)
y = df['Cover_Type']

"""### Data Spliting"""

x_train , x_test , y_train , y_test = train_test_split(X,y,test_size=0.2,random_state=42)

"""# **Decision Tree**"""

model = DecisionTreeClassifier(random_state=42,max_depth = 20)
model.fit(x_train,y_train)

y_pred = model.predict(x_test)

"""### Evaluation of Decision Tree Model"""

print('Decision Tree Model')
print('Acurracy score' , accuracy_score(y_test,y_pred))
print('Precision score' , precision_score(y_test,y_pred,average='weighted'))
print('Recall score' , recall_score(y_test,y_pred,average='weighted'))
print('F1 score' , f1_score(y_test,y_pred,average='weighted'))

print('\nClassification Report', classification_report(y_test,y_pred))

print('\nConfusion Matrix')
plt.figure(figsize=(8,8))
sns.heatmap(confusion_matrix(y_test,y_pred),annot=True,fmt='d')
plt.ylabel('Actual Values')
plt.xlabel('Predicted Values')
plt.title("Confusion Matrix - Decision Tree")
plt.show()

"""### Checking for Overfitting and Underfitting"""

# Training accuracy
train_score = model.score(x_train, y_train)

# Testing accuracy
test_score = model.score(x_test, y_test)

print("Training Accuracy:", train_score)
print("Testing Accuracy:", test_score)

"""### Feature Importance by DecisionTree"""

importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8,8))
plt.bar(range(15),importances[indices[:15]],align="center")
plt.xticks(range(15),[columns[i] for i in indices[:15]], rotation=90)
plt.title("Top 15 Important Features - Decision Tree")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.show()

"""### **Hyperparameter Tuning in DecisionTree**"""

params = {'max_depth': [10,20],
          'min_samples_split': [2,5,10],
          'criterion': ['gini','entropy']}

grid_model = GridSearchCV(estimator = model,cv=3, param_grid= params,scoring='accuracy', n_jobs=-1)
grid_model.fit(x_train,y_train)

print('\nyperparameter Tuning in DecisionTree')
print('Best Score' , grid_model.best_score_)
print('Best Parameters' , grid_model.best_params_)

"""### Test Best Model"""

grid_best_model = grid_model.best_estimator_
grid_y_pred = grid_best_model.predict(x_test)

"""### Evaluation of Tree Model after Hyperparameter Tuning"""

print('Decision Tree Model--Hyperparameter Tuning')
print('Acurracy score' , accuracy_score(y_test,grid_y_pred))
print('Precision score' , precision_score(y_test,grid_y_pred,average='weighted'))
print('Recall score' , recall_score(y_test,grid_y_pred,average='weighted'))
print('F1 score' , f1_score(y_test,grid_y_pred,average='weighted'))

print('\nClassification Report', classification_report(y_test,grid_y_pred))

print('\nConfusion Matrix')
plt.figure(figsize=(8,8))
sns.heatmap(confusion_matrix(y_test,grid_y_pred),annot=True,fmt='d')
plt.ylabel('Actual Values')
plt.xlabel('Predicted Values')
plt.title("Confusion Matrix - Decision Tree After Hyperparameter Tuning")
plt.show()

"""### Overfitting and Underfitting testing after Hyperparameter Tuning"""

grid_model_tarin_score = grid_best_model.score(x_train, y_train)
grid_model_test_score = grid_best_model.score(x_test, y_test)

print("Training Accuracy:", grid_model_tarin_score)
print("Testing Accuracy:", grid_model_test_score)

"""### Comparison before and after hyperparameter Tuning"""

print("Before Hyperparameter Tuning")
print("Training Accuracy:", train_score)
print("Testing Accuracy:", test_score)
print("\nAfter Hyperparameter Tuning")
print("Training Accuracy:", grid_model_tarin_score)
print("Testing Accuracy:", grid_model_test_score)

"""# **Random Forest**"""

rf_model = RandomForestClassifier(n_estimators=100,random_state=42,max_depth=25)
rf_model.fit(x_train,y_train)

rf_y_pred = rf_model.predict(x_test)

"""### Evaluation of Random Forest Model"""

print('Random Forest Model')
print('Acurracy score' , accuracy_score(y_test,rf_y_pred))
print('Precision score' , precision_score(y_test,rf_y_pred,average='weighted'))
print('Recall score' , recall_score(y_test,rf_y_pred,average='weighted'))
print('F1 score' , f1_score(y_test,rf_y_pred,average='weighted'))

print('\nClassification Report', classification_report(y_test,rf_y_pred))

print('\nConfusion Matrix')
plt.figure(figsize=(8,8))
sns.heatmap(confusion_matrix(y_test,rf_y_pred),annot=True,fmt='d')
plt.ylabel('Actual Values')
plt.xlabel('Predicted Values')
plt.title("Confusion Matrix - Random Forest")
plt.show()

"""### Checking For overfitting and underfitting"""

rf_train_score = rf_model.score(x_train, y_train)
rf_test_score = rf_model.score(x_test, y_test)

print("Training Accuracy:", rf_train_score)
print("Testing Accuracy:", rf_test_score)

"""### Feature importance by RandomForest"""

importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8,8))
plt.bar(range(15),importances[indices[:15]],align="center")
plt.xticks(range(15),[columns[i] for i in indices[:15]], rotation=90)
plt.title("Top 15 Important Features - Random Forest")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.show()

"""## **Hyperparameter tuning in Random Forest (RandomizedSearchCV)**"""

# Increase for better perfomance also increase n_iter and cv in training model
param_dist = {
    'n_estimators': [50,100, 150],
    'max_depth': [None, 20, 30],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2']
}

rf_rand_model = RandomizedSearchCV(estimator = rf_model,cv=3, param_distributions= param_dist,scoring='accuracy', n_jobs=-1,verbose=2,n_iter=4,random_state=42)
rf_rand_model.fit(x_train,y_train)

print('Best Score' , rf_rand_model.best_score_)
print('Best Parameters' , rf_rand_model.best_params_)

"""### Test Best Model"""

rf_best_model = rf_rand_model.best_estimator_
rf_bmodel_y_pred = rf_best_model.predict(x_test)

"""### Evaluation of Random Forest Model after Hyperparameter Tuning"""

print('Random Forest Model--Hyperparameter Tuning')
print('Acurracy score' , accuracy_score(y_test,rf_bmodel_y_pred))
print('Precision score' , precision_score(y_test,rf_bmodel_y_pred,average='weighted'))
print('Recall score' , recall_score(y_test,rf_bmodel_y_pred,average='weighted'))
print('F1 score' , f1_score(y_test,rf_bmodel_y_pred,average='weighted'))

print('\nClassification Report', classification_report(y_test,rf_bmodel_y_pred))

print('\nConfusion Matrix')
plt.figure(figsize=(8,8))
sns.heatmap(confusion_matrix(y_test,rf_bmodel_y_pred),annot=True,fmt='d')
plt.ylabel('Actual Values')
plt.xlabel('Predicted Values')
plt.title("Confusion Matrix - Random Forest After Hyperparameter Tuning")
plt.show()

"""### Checking For overfitting and underfitting After Hyperparameter Tuning"""

rf_best_model_tarin_score = rf_best_model.score(x_train, y_train)
rf_best_model_test_score = rf_best_model.score(x_test, y_test)

print("Training Accuracy:", rf_best_model_tarin_score)
print("Testing Accuracy:", rf_best_model_test_score)

"""### Comparison before and after hyperparameter Tuning"""

print("Before Hyperparameter Tuning")
print("Training Accuracy:", rf_train_score)
print("Testing Accuracy:", rf_test_score)

print("\nAfter Hyperparameter Tuning")
print("Training Accuracy:", rf_best_model_tarin_score)
print("Testing Accuracy:", rf_best_model_test_score)

"""# **XGBoost**

### Adjusting Labels
"""

# Adjust labels from 1-7 to 0-6 because XGBoost requires class labels to start from 0
LabelEncoder = LabelEncoder()
y_train_enc = LabelEncoder.fit_transform(y_train)
y_test_enc = LabelEncoder.transform(y_test)

xgb_model = xgb.XGBClassifier(objective='multi:softmax', num_class=7, random_state=42, eval_metric='mlogloss')
xgb_model.fit(x_train, y_train_enc)

xgb_y_pred = xgb_model.predict(x_test)

"""### Evaluation Of XGBoost Model"""

print('XGBoost Model')
print('Acurracy score' , accuracy_score(y_test_enc,xgb_y_pred))
print('Precision score' , precision_score(y_test_enc,xgb_y_pred,average='weighted'))
print('Recall score' , recall_score(y_test_enc,xgb_y_pred,average='weighted'))
print('F1 score' , f1_score(y_test_enc,xgb_y_pred,average='weighted'))

print('\nClassification Report', classification_report(y_test_enc,xgb_y_pred))

print('\nConfusion Matrix')
plt.figure(figsize=(8,8))
sns.heatmap(confusion_matrix(y_test_enc,xgb_y_pred),annot=True,fmt='d')
plt.ylabel('Actual Values')
plt.xlabel('Predicted Values')
plt.title("Confusion Matrix - XGBoost")
plt.show()

"""### Checking for Overfitting and Underfitting"""

xgb_train_score = xgb_model.score(x_train, y_train_enc)
xgb_test_score = xgb_model.score(x_test, y_test_enc)

print("Training Accuracy:", xgb_train_score)
print("Testing Accuracy:", xgb_test_score)

"""### Feature importances by XGBoost"""

importances = xgb_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8,8))
plt.bar(range(15),importances[indices[:15]],align="center")
plt.xticks(range(15),[columns[i] for i in indices[:15]], rotation=90)
plt.title("Top 15 Important Features - XGBoost")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.show()

"""## **Hyperparameter tuning in XGBoost (RandomizedSearchCV)**"""

param_dist = {
    'n_estimators': [100, 200],
    'max_depth': [10, 15],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.9],
    'colsample_bytree': [0.8, 1.0]
}

xgb_rand_model = RandomizedSearchCV(estimator = xgb_model,cv=3, param_distributions= param_dist,scoring='accuracy', n_jobs=-1,verbose=2,n_iter=4,random_state=42)
xgb_rand_model.fit(x_train,y_train_enc)

print('Best Score' , xgb_rand_model.best_score_)
print('Best Parameters' , xgb_rand_model.best_params_)

"""### Test Best Model"""

xgb_best_model = xgb_rand_model.best_estimator_
xgb_bmodel_y_pred = xgb_best_model.predict(x_test)

"""### Evaluation of Model after Hyperparameter Tuning"""

print('XGBoost Model--Hyperparameter Tuning')
print('Acurracy score' , accuracy_score(y_test_enc,xgb_bmodel_y_pred))
print('Precision score' , precision_score(y_test_enc,xgb_bmodel_y_pred,average='weighted'))
print('Recall score' , recall_score(y_test_enc,xgb_bmodel_y_pred,average='weighted'))
print('F1 score' , f1_score(y_test_enc,xgb_bmodel_y_pred,average='weighted'))

print('\nClassification Report', classification_report(y_test_enc,xgb_bmodel_y_pred))

print('\nConfusion Matrix')
plt.figure(figsize=(8,8))
sns.heatmap(confusion_matrix(y_test_enc,xgb_bmodel_y_pred),annot=True,fmt='d')
plt.ylabel('Actual Values')
plt.xlabel('Predicted Values')
plt.title("Confusion Matrix - XGBoost After Hyperparameter Tuning")
plt.show()

"""### Checking for Overfitting and Underfitting After Hyperparameter Tuning"""

xgb_best_model_tarin_score = xgb_best_model.score(x_train, y_train_enc)
xgb_best_model_test_score = xgb_best_model.score(x_test, y_test_enc)

print("Training Accuracy:", xgb_best_model_tarin_score)
print("Testing Accuracy:", xgb_best_model_test_score)

"""### Comparion Before and After Hyperparameter Tuning"""

print("Before Hyperparameter Tuning")
print("Training Accuracy:", xgb_train_score)
print("Testing Accuracy:", xgb_test_score)

print("\nAfter Hyperparameter Tuning")
print("Training Accuracy:", xgb_best_model_tarin_score)
print("Testing Accuracy:", xgb_best_model_test_score)

"""## **Comparison Between All Models**"""

print("Comparison by Accuracy Score")
print("\nDecision Tree Model")
print("Acurracy score" , accuracy_score(y_test,y_pred))
print("\nRandom Forest Model")
print("Acurracy score" , accuracy_score(y_test,rf_y_pred))
print("\nXGBoost Model")
print("Acurracy score" , accuracy_score(y_test_enc,xgb_y_pred))

print("\nDecision Tree Model--Hyperparameter Tuning")
print("Acurracy score" , accuracy_score(y_test,grid_y_pred))
print("\nRandom Forest Model--Hyperparameter Tuning")
print("Acurracy score" , accuracy_score(y_test,rf_bmodel_y_pred))
print("\nXGBoost Model--Hyperparameter Tuning")
print("Acurracy score" , accuracy_score(y_test_enc,xgb_bmodel_y_pred))

print("Comparison by Training and Testing Accuracy")
print("\nDecision Tree Model")
print("Training Accuracy:", train_score)
print("Testing Accuracy:", test_score)

print("\nRandom Forest Model")
print("Training Accuracy:", rf_train_score)
print("Testing Accuracy:", rf_test_score)

print("\nXGBoost Model")
print("Training Accuracy:", xgb_train_score)
print("Testing Accuracy:", xgb_test_score)

print("\nDecision Tree Model--Hyperparameter Tuning")
print("Training Accuracy:", grid_model_tarin_score)
print("Testing Accuracy:", grid_model_test_score)

print("\nRandom Forest Model--Hyperparameter Tuning")
print("Training Accuracy:", rf_best_model_tarin_score)
print("Testing Accuracy:", rf_best_model_test_score)

print("\nXGBoost Model--Hyperparameter Tuning")
print("Training Accuracy:", xgb_best_model_tarin_score)
print("Testing Accuracy:", xgb_best_model_test_score)