
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score

# Actual class labels
y_actual = [1, 0, 1, 1, 0, 0, 1, 0, 1, 0]

# Predicted class labels
y_predicted = [1, 0, 1, 0, 0, 1, 1, 0, 1, 0]

# Create binary confusion matrix
cm = confusion_matrix(y_actual, y_predicted)

print("Binary Confusion Matrix:")
print(cm)

# Calculate performance metrics
accuracy = accuracy_score(y_actual, y_predicted)
precision = precision_score(y_actual, y_predicted)
recall = recall_score(y_actual, y_predicted)
f1 = f1_score(y_actual, y_predicted)

print("\nPerformance Evaluation:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Visualize confusion matrix
sns.heatmap(cm, annot=True, fmt='d',
            cmap='Greens',
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Binary Confusion Matrix")
plt.show()
