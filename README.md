# Income Classification with Logistic Regression & SVM  
### Complete Machine Learning Pipeline (Data Cleaning → Encoding → Scaling → CV → Tuning → Evaluation)

This notebook develops a full Machine Learning pipeline to classify income levels (>50K vs ≤50K) using the **Income dataset**.  
The workflow includes:

- **Data cleaning**  
- **Handling missing values** (group-wise mode + Unknown category)
- **Encoding categorical variables** (ordinal, binary, one-hot)
- **Feature scaling** (StandardScaler)
- **Train–test split with stratification**
- **Baseline models** (Logistic Regression, SVM)
- **10-fold cross-validation**
- **Hyperparameter tuning (GridSearchCV)**
- **Final evaluation:** Accuracy, Precision, Recall, F1, Confusion Matrix, ROC–AUC

The final tuned SVM model achieves **~0.82 accuracy** and **~0.86 AUC**, performing slightly better than Logistic Regression overall.
