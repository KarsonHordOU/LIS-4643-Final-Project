
# Final Project - Credit Card Fraud Detection
# Decision Tree Classification


# Step 1: Data Preparation

# Load necessary libraries
library(caret)
library(rpart)
library(rpart.plot)

# Set and display working directory
setwd("C:/Users/iitwr/OneDrive - University of Oklahoma/LIS4643 Final")
getwd()

# Import the dataset
fraudData <- read.csv("creditcard.csv")

# Preview the dataset
head(fraudData)

# Check dataset dimensions
dim(fraudData)

# Check variable names
colnames(fraudData)

# Explore the dataset
summary(fraudData)
str(fraudData)

# Check for missing values
colSums(is.na(fraudData))

# Remove observations with missing values, if any
fraudData <- na.omit(fraudData)

# Convert Class into a factor
# 0 = Legitimate transaction
# 1 = Fraudulent transaction
fraudData$Class <- factor(
  fraudData$Class,
  levels = c(0, 1)
)

# Check class distribution
table(fraudData$Class)

# Calculate class percentages
prop.table(table(fraudData$Class)) * 100

# Check for duplicate observations
sum(duplicated(fraudData))

# Duplicates are not automatically removed because
# identical recorded features may represent real transactions.


# Step 2: Data Visualization

# Visualize the distribution of transaction classes
barplot(table(fraudData$Class),
        main = "Distribution of Transaction Classes",
        names.arg = c("Legitimate", "Fraudulent"),
        ylab = "Number of Transactions",
        col = c("lightblue", "salmon"))

# Visualize the distribution of transaction amounts
hist(fraudData$Amount,
     main = "Distribution of Transaction Amounts",
     xlab = "Transaction Amount",
     col = "lightblue",
     breaks = 50)

# Log transformation for visualization
# log1p allows transaction amounts of zero
hist(log1p(fraudData$Amount),
     main = "Log-Transformed Transaction Amounts",
     xlab = "Log(Transaction Amount + 1)",
     col = "lightgreen",
     breaks = 50)

# Compare transaction amounts by class
boxplot(log1p(Amount) ~ Class,
        data = fraudData,
        main = "Transaction Amount by Class",
        xlab = "Transaction Class",
        ylab = "Log(Transaction Amount + 1)",
        names = c("Legitimate", "Fraudulent"),
        col = c("lightblue", "salmon"))

# Compare selected anonymized variables by class
boxplot(V14 ~ Class,
        data = fraudData,
        main = "V14 by Transaction Class",
        xlab = "Transaction Class",
        ylab = "V14",
        col = c("lightblue", "salmon"))

boxplot(V17 ~ Class,
        data = fraudData,
        main = "V17 by Transaction Class",
        xlab = "Transaction Class",
        ylab = "V17",
        col = c("lightblue", "salmon"))

# Create a smaller sample for pair plots
# Include fraud cases so they remain visible

set.seed(123)

legitimateData <- fraudData[fraudData$Class == "0", ]
fraudulentData <- fraudData[fraudData$Class == "1", ]

plotData <- rbind(
  legitimateData[
    sample(nrow(legitimateData),
           min(1000, nrow(legitimateData))), ],
  fraudulentData
)

# Create pair plots for selected features
pairs(~V10 + V12 + V14 + V17 + Amount,
      data = plotData,
      col = ifelse(plotData$Class == "1",
                   "red", "gray"),
      pch = 16,
      main = "Pair Plots of Transaction Features")

# Red points = Fraudulent transactions
# Gray points = Legitimate transactions


# Step 3: Data Splitting

# Set a seed for reproducible results
set.seed(123)

# Split the dataset into training and testing sets
# 70% training and 30% testing
index <- createDataPartition(
  fraudData$Class,
  p = 0.7,
  list = FALSE
)

trainData <- fraudData[index, ]
testData <- fraudData[-index, ]

# Review the training and testing datasets
dim(trainData)
dim(testData)

# Check class distribution
table(trainData$Class)
table(testData$Class)

# Check class percentages
prop.table(table(trainData$Class)) * 100
prop.table(table(testData$Class)) * 100


# Step 4: Model Training

# Train the original decision tree
set.seed(123)

fraudTree <- rpart(
  Class ~ .,
  data = trainData,
  method = "class"
)

# View the original decision tree
print(fraudTree)

# Review the complexity parameter table
print(fraudTree$cptable)

# Visualize the original decision tree
rpart.plot(fraudTree,
           main = "Original Fraud Detection Tree",
           type = 2,
           extra = 104)

# Review variable importance
print(fraudTree$variable.importance)

# Visualize variable importance
if (length(fraudTree$variable.importance) > 0) {
  barplot(
    sort(fraudTree$variable.importance,
         decreasing = TRUE),
    main = "Original Model Variable Importance",
    ylab = "Importance",
    col = "lightblue",
    las = 2
  )
}


# Step 5: Model Evaluation

# Make predictions using the original decision tree
predictions <- predict(
  fraudTree,
  newdata = testData,
  type = "class"
)

# Create a confusion matrix
# Class 1 is the positive class (fraud)
originalConfusionMatrix <- confusionMatrix(
  predictions,
  testData$Class,
  positive = "1",
  mode = "everything"
)

# Print the confusion matrix
print(originalConfusionMatrix)

# Calculate evaluation metrics
originalAccuracy <- originalConfusionMatrix$overall["Accuracy"]
originalPrecision <- originalConfusionMatrix$byClass["Precision"]
originalRecall <- originalConfusionMatrix$byClass["Recall"]
originalF1 <- originalConfusionMatrix$byClass["F1"]
originalSpecificity <- originalConfusionMatrix$byClass["Specificity"]

# Display evaluation metrics
originalMetrics <- data.frame(
  Accuracy = originalAccuracy,
  Precision = originalPrecision,
  Recall = originalRecall,
  F1_Score = originalF1,
  Specificity = originalSpecificity
)

print(originalMetrics)

# Calculate baseline accuracy
# Accuracy if every transaction is predicted as legitimate
baselineAccuracy <- mean(testData$Class == "0")

print(paste("Baseline Accuracy:", baselineAccuracy))


# Step 6: Model Optimization - Pruning

# Review complexity parameter values
print(fraudTree$cptable)

# Visualize cross-validation error
plotcp(fraudTree)

# Find the CP value with the lowest cross-validation error
bestCP <- fraudTree$cptable[
  which.min(fraudTree$cptable[, "xerror"]), "CP"
]

print(bestCP)

# Prune the decision tree
prunedTree <- prune(
  fraudTree,
  cp = bestCP
)

# Review the pruned tree
print(prunedTree)
print(prunedTree$cptable)

# Visualize the pruned decision tree
rpart.plot(prunedTree,
           main = "Pruned Fraud Detection Tree",
           type = 2,
           extra = 104)

# Make predictions using the pruned tree
prunedPredictions <- predict(
  prunedTree,
  newdata = testData,
  type = "class"
)

# Create a confusion matrix
prunedConfusionMatrix <- confusionMatrix(
  prunedPredictions,
  testData$Class,
  positive = "1",
  mode = "everything"
)

print(prunedConfusionMatrix)

# Calculate evaluation metrics
prunedAccuracy <- prunedConfusionMatrix$overall["Accuracy"]
prunedPrecision <- prunedConfusionMatrix$byClass["Precision"]
prunedRecall <- prunedConfusionMatrix$byClass["Recall"]
prunedF1 <- prunedConfusionMatrix$byClass["F1"]
prunedSpecificity <- prunedConfusionMatrix$byClass["Specificity"]

# Display evaluation metrics
prunedMetrics <- data.frame(
  Accuracy = prunedAccuracy,
  Precision = prunedPrecision,
  Recall = prunedRecall,
  F1_Score = prunedF1,
  Specificity = prunedSpecificity
)

print(prunedMetrics)


# Step 7: Model Optimization - Class Balancing

# Address class imbalance using undersampling
# Only balance the training dataset
# Keep the testing dataset unchanged

set.seed(123)

# Separate the training data by class
legitimateTrain <- trainData[trainData$Class == "0", ]
fraudulentTrain <- trainData[trainData$Class == "1", ]

# Randomly sample legitimate transactions
# Use an equal number of legitimate and fraudulent cases
legitimateSample <- legitimateTrain[
  sample(nrow(legitimateTrain),
         nrow(fraudulentTrain)), ]

# Combine the two classes
balancedTrain <- rbind(
  legitimateSample,
  fraudulentTrain
)

# Randomize the order of observations
balancedTrain <- balancedTrain[
  sample(nrow(balancedTrain)), ]

# Check the balanced dataset
dim(balancedTrain)
table(balancedTrain$Class)

# Train a decision tree using the balanced data
balancedTree <- rpart(
  Class ~ .,
  data = balancedTrain,
  method = "class"
)

# Review the balanced decision tree
print(balancedTree)
print(balancedTree$cptable)

# Visualize the balanced decision tree
rpart.plot(balancedTree,
           main = "Balanced Fraud Detection Tree",
           type = 2,
           extra = 104)

# Review variable importance
print(balancedTree$variable.importance)

# Visualize variable importance
if (length(balancedTree$variable.importance) > 0) {
  barplot(
    sort(balancedTree$variable.importance,
         decreasing = TRUE),
    main = "Balanced Model Variable Importance",
    ylab = "Importance",
    col = "lightgreen",
    las = 2
  )
}

# Make predictions using the original testing dataset
balancedPredictions <- predict(
  balancedTree,
  newdata = testData,
  type = "class"
)

# Create a confusion matrix
balancedConfusionMatrix <- confusionMatrix(
  balancedPredictions,
  testData$Class,
  positive = "1",
  mode = "everything"
)

print(balancedConfusionMatrix)

# Calculate evaluation metrics
balancedAccuracy <- balancedConfusionMatrix$overall["Accuracy"]
balancedPrecision <- balancedConfusionMatrix$byClass["Precision"]
balancedRecall <- balancedConfusionMatrix$byClass["Recall"]
balancedF1 <- balancedConfusionMatrix$byClass["F1"]
balancedSpecificity <- balancedConfusionMatrix$byClass["Specificity"]

# Display evaluation metrics
balancedMetrics <- data.frame(
  Accuracy = balancedAccuracy,
  Precision = balancedPrecision,
  Recall = balancedRecall,
  F1_Score = balancedF1,
  Specificity = balancedSpecificity
)

print(balancedMetrics)


# Step 8: Compare All Three Models

# Create a comparison table
modelComparison <- data.frame(
  Model = c("Original Tree",
            "Pruned Tree",
            "Balanced Tree"),
  Accuracy = c(originalAccuracy,
               prunedAccuracy,
               balancedAccuracy),
  Precision = c(originalPrecision,
                prunedPrecision,
                balancedPrecision),
  Recall = c(originalRecall,
             prunedRecall,
             balancedRecall),
  F1_Score = c(originalF1,
               prunedF1,
               balancedF1),
  Specificity = c(originalSpecificity,
                  prunedSpecificity,
                  balancedSpecificity)
)

# Display model comparison
print(modelComparison)

# Compare the number of splits
originalSplits <- sum(fraudTree$frame$var != "<leaf>")
prunedSplits <- sum(prunedTree$frame$var != "<leaf>")
balancedSplits <- sum(balancedTree$frame$var != "<leaf>")

print(paste("Original Tree Splits:", originalSplits))
print(paste("Pruned Tree Splits:", prunedSplits))
print(paste("Balanced Tree Splits:", balancedSplits))

# Compare the evaluation metrics visually
metricMatrix <- as.matrix(modelComparison[, 2:6])

barplot(
  t(metricMatrix),
  beside = TRUE,
  names.arg = modelComparison$Model,
  col = c("lightblue", "lightgreen",
          "salmon", "orange", "purple"),
  ylim = c(0, 1.2),
  main = "Fraud Detection Model Comparison",
  ylab = "Performance Score",
  legend.text = colnames(metricMatrix),
  args.legend = list(x = "topright", cex = 0.7)
)

# Compare confusion matrices
print(originalConfusionMatrix$table)
print(prunedConfusionMatrix$table)
print(balancedConfusionMatrix$table)

# Export model comparison results
write.csv(modelComparison,
          "Fraud_Model_Comparison.csv",
          row.names = FALSE)

