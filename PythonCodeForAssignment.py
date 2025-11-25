# Originally I used import kagglehub to download the csv file for the dataset.
# But it downloaded the file to the /.cache folder.
# I was unsure how other PCs would react with the kagglehub import so I decided to 
# just move the csv file to the folder next to the python code and reference the data
# relative to the python file
#
#-----------------------------------------
#import kagglehub
#
# Download data
#path = kagglehub.dataset_download("zahranusrat/students-performance-in-exams")
#
#print("Path to dataset files:", path)
#-----------------------------------------
#
# Above is was original code I did used (taken from Kaggle).
#


import pandas as pd
import os
import matplotlib.pyplot as plt 
import numpy as np
import scipy.stats as stats
import seaborn as sns
from scipy.stats import shapiro
from scipy.stats import ttest_1samp
from scipy.stats import f_oneway
from scipy.stats import chi2_contingency
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.decomposition import PCA
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


# Using the os library, so I can find this file
pythonFile = os.path.dirname(__file__)

# The data file relative to the python file
relativePath = os.path.join("Data", "StudentsPerformance.csv")

# Combine paths
fullPath = os.path.join(pythonFile, relativePath)

# Check if it works (it does)
df = pd.read_csv(fullPath)
print(df.head())
    
# Data Clean up by removing any empty cells
print("Original Length:", len(df))
df = df.dropna()
print("New Length:", len(df))


categoricalFeatures = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']

# check categorical for anomalies
for column in categoricalFeatures:
    print(f"\nUnique Values for '{column}'")
    print(df[column].value_counts())
    print("")

# check numerical for anomalies
numericalColumns = ['math score', 'reading score', 'writing score']
print("\nStatistical Summary:")
print(df[numericalColumns].describe())
plt.figure(figsize=(15, 5)) 
plt.subplot(1, 3, 1)
df.boxplot(column=['math score'])
plt.title('Math Score Distribution')
plt.ylabel('Score')
plt.subplot(1, 3, 2)
df.boxplot(column=['reading score'])
plt.title('Reading Score Distribution')
plt.ylabel('Score')
plt.subplot(1, 3, 3)
df.boxplot(column=['writing score'])
plt.title('Writing Score Distribution')
plt.ylabel('Score')
plt.show() 



# more visualisation
genderMeans = df.groupby('gender')[['math score', 'reading score', 'writing score']].mean()
labels = ['Math', 'Reading', 'Writing']
maleScores = genderMeans.loc['male']
femaleScores = genderMeans.loc['female']
x = np.arange(len(labels))
width = 0.35 
fig, ax = plt.subplots(figsize=(10, 6)) 
rects1 = ax.bar(x - width/2, maleScores, width, label='Male')
rects2 = ax.bar(x + width/2, femaleScores, width, label='Female')
ax.set_ylabel('Mean Score')
ax.set_title('Mean Scores by Gender and Subject')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()
plt.show()



# new feature of the average scores
df['average score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)

parentEducationMeans = df.groupby('parental level of education')['average score'].mean()
orderOfEducation = ['some high school', 'high school', 'some college', "associate's degree", "bachelor's degree", "master's degree"]
parentEducationMeans = parentEducationMeans.reindex(orderOfEducation)
plt.figure(figsize=(12, 7)) 
plt.bar(parentEducationMeans.index, parentEducationMeans.values, color='skyblue')
plt.xlabel('Parental Level of Education')
plt.ylabel('Mean of Scores')
plt.title('Parental Education vs Scores')
plt.show()



# visualisation of normality
plt.figure(figsize=(8, 6))
stats.probplot(df['average score'], dist="norm", plot=plt)
plt.title("Q-Q Plot of Average Scores")
plt.xlabel("Theoretical Quantiles")
plt.ylabel("Ordered Scores")
plt.show()

# shapiro to confirm/reject normality
stat, pValue = shapiro(df['average score'])
print("")
print("Shapiro-Wilk Statistic:",stat)
print("P-Value:", pValue)

# visualise distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['average score'], kde=True, bins=30, color='skyblue')
plt.title('Distribution of Average Student Scores')
plt.xlabel('Average Score')
plt.ylabel('Frequency')
plt.grid(axis='y', alpha=0.75)
plt.show()



# 1 sample t-test to show usage against popmean of 60
tScore, pValue1Samp = ttest_1samp(a=df['average score'], popmean=60)
print("")
print("One Sample T-test")
print("T-Statistic:", tScore)
print("P-Value:", pValue1Samp)



# ANOVA of average vs parental education
educationLevels = df['parental level of education'].unique()
groupedScores = [df[df['parental level of education'] == level]['average score'] for level in educationLevels]
fStat, pValueANOVA = f_oneway(*groupedScores)
print("")
print("ANOVA test for Average Score vs Parental Education")
print("F-Statistic:", fStat)
print("P-Value:",pValueANOVA)



# chi-square if parent education has effect on lunch
contingencyTable = pd.crosstab(df['parental level of education'], df['lunch'])
chi2Stat, pValueChi2, dof, expectedFreq = chi2_contingency(contingencyTable)
print("")
print("Chi-Squared for Parental Education relation to free/reduced lunch")
print("Chi-Square Statistic", chi2Stat)
print("P-value:", pValueChi2)
print("Degrees of Freedom:", dof)



# creating a simple regression model with parental education
educationMapping = {level: i for i, level in enumerate(orderOfEducation)}
# make the levels in ordinal
df['education number'] = df['parental level of education'].map(educationMapping)
Y = df['average score']
X = df['education number']
X = sm.add_constant(X)
model = sm.OLS(Y, X).fit()
print("")
print(model.summary())



# visual residuals for the model
predictions = model.predict(X)
residuals = Y - predictions
plt.figure(figsize=(10, 6))
plt.scatter(predictions, residuals, alpha=0.5)
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Residual Plot')
plt.xlabel('Predicted Average Score')
plt.ylabel('Residuals (Actual - Predicted)')
plt.grid(True)
plt.show()



# create a multiple regression model
Ymulti = df['average score']
# not needed for code, however i was getting errors with my code and forcing all categorical into strings fixed the issue
for col in categoricalFeatures:
    df[col] = df[col].astype(str)
# dummies is better than ordinal for some features like ethnicity 
XmultiDummies = pd.get_dummies(df[categoricalFeatures], drop_first=True, dtype=int)
Xmulti = sm.add_constant(XmultiDummies)
multiModel = sm.OLS(Ymulti, Xmulti).fit()
print("")
print(multiModel.summary())



# residual analysis of our multiregression model
multiPredictions = multiModel.predict(Xmulti)
multiResiduals = Ymulti - multiPredictions
plt.figure(figsize=(10, 6))
sns.scatterplot(x=multiPredictions, y=multiResiduals, alpha=0.6)
plt.axhline(y=0, color='red', linestyle='--')
plt.title('Residual Plot')
plt.xlabel('Predicted Average Score')
plt.ylabel('Residuals (Actual - Predicted)')
plt.grid(True)
plt.show()



# use scaler to ensure all variables are equal for ridge and LASSO model
scaler = StandardScaler()
XDummiesScaled = scaler.fit_transform(XmultiDummies)

ridgeModel = Ridge(alpha=1.0)
ridgeModel.fit(XDummiesScaled, Ymulti)

lassoModel = Lasso(alpha=1.0)
lassoModel.fit(XDummiesScaled, Ymulti)

# Drop constant cause other models don't use it
multiCoefs = multiModel.params.drop('const')

coeffComparison = pd.DataFrame({
    'OLS_Coefficients': multiCoefs,
    'Ridge_Coefficients': ridgeModel.coef_,
    'LASSO_Coefficients': lassoModel.coef_
}, index=XmultiDummies.columns)
print("")
print(coeffComparison)


# comparing r2 values.
MultiModelr2 = multiModel.rsquared_adj
ridgeModelr2 = ridgeModel.score(XDummiesScaled, Ymulti)
lassoModelr2 = lassoModel.score(XDummiesScaled, Ymulti)
print("")
print("Original MultiModel Adj. R-squared:", MultiModelr2)
print("Ridge Regression R-squared:", ridgeModelr2)
print("LASSO Regression R-squared:", lassoModelr2)



# variables for PCA
variables = ['math score', 'reading score', 'writing score']
variablesScores = df[variables]
scalerpca = StandardScaler()
variablesScoresScaled = scalerpca.fit_transform(variablesScores)
pca = PCA(n_components=3)
pca.fit(variablesScoresScaled)

explainedVariance = pca.explained_variance_ratio_
print("")
for i, variance in enumerate(explainedVariance):
    print("Principal Component", i+1, ":", variance, "(", variance*100, "%)")

# compare the PCA loadings
loadings = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2', 'PC3'], index=variables)
print("")
print("Table showing how each score contributes to the new components.")
print(loadings)



# manual gradient descent
YgradDescent = df['average score'].values

for col in categoricalFeatures:
    df[col] = df[col].astype(str)
XgradDescent = pd.get_dummies(df[categoricalFeatures], drop_first=True, dtype=int)

scaler = StandardScaler()
XScaledGrad = scaler.fit_transform(XgradDescent)
Xbias = np.c_[np.ones((XScaledGrad.shape[0], 1)), XScaledGrad]
stepSize = 0.01
numberOfSteps = 1000
observations, features = Xbias.shape
np.random.seed(42)
theta = np.random.randn(features, 1)
 
for i in range(numberOfSteps):
    gradients = 2/observations * Xbias.T.dot(Xbias.dot(theta) - YgradDescent.reshape(-1, 1))
    theta = theta - stepSize * gradients

manualIntercept = theta[0][0]
manualCoefficients = theta[1:].flatten() 
print("")
print("Manual Gradient Intercept:", manualIntercept)
print("Manual Gradient Coefficients:")
manualCoef = pd.Series(manualCoefficients, index=XgradDescent.columns)
print(manualCoef)



# using sklearn optimiser
skLearnModel = SGDRegressor(max_iter=1000, eta0=0.01, penalty=None, random_state=42)
skLearnModel.fit(XScaledGrad, YgradDescent)
skLearnIntercept = skLearnModel.intercept_[0]
skLearnCoefficients = skLearnModel.coef_
sklearnCoef = pd.Series(skLearnCoefficients, index=XgradDescent.columns)
print("")
print("skLearn Intercept:", skLearnIntercept)
print("skLearn Coefficients:")
print(sklearnCoef)



# compare our model with sklearn
Y = df['average score'].values
XUnscaled = pd.get_dummies(df[categoricalFeatures], drop_first=True, dtype=int)
scaler = StandardScaler()
XScaled = scaler.fit_transform(XUnscaled)

# 80:20 split, unscales and scaled data
XTrain, XTest, YTrain, YTest = train_test_split(XUnscaled, Y, test_size=0.2, random_state=42)
XScaledTrain, XScaledTest, YTrain, YTest = train_test_split(XScaled, Y, test_size=0.2, random_state=42)

# Our original multiModel uses the unscaled data 
XTrainConst = sm.add_constant(XTrain)
XTestConst = sm.add_constant(XTest)
multiModel = sm.OLS(YTrain, XTrainConst).fit()
multiModelPredictions = multiModel.predict(XTestConst)
multiModelMSE = mean_squared_error(YTest, multiModelPredictions)

# The skLearnModel needs to use the scaled data
skLearnModel = SGDRegressor(max_iter=1000, eta0=0.01, penalty=None, random_state=42)
skLearnModel.fit(XScaledTrain, YTrain)
skLearnPredictions = skLearnModel.predict(XScaledTest)
skLearnMSE = mean_squared_error(YTest, skLearnPredictions)

print("")
print("Mean Squared Error of Multiregression Model vs SciKit-Learn Model")
print("")
print("Statsmodels OLS Model MSE:", multiModelMSE)
print("")
print("Scikit-learn SGD Model MSE:", skLearnMSE)




