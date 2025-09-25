from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn import naive_bayes
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score


def MultinomialNBAlgo(x_train_vft, y_train, x_test_vft, y_test, vec):
    try:
        print("Multinomial Naive Bayes")
        mnb = naive_bayes.MultinomialNB()
        mnb.fit(x_train_vft, y_train)
        y_predict_class = mnb.predict(x_test_vft)
        print("Confusion Matrix")
        print(confusion_matrix(y_test, y_predict_class))
        print('Accuracy Score :', accuracy_score(y_test, y_predict_class))
        
        # Only calculate ROC AUC for binary classification
        try:
            print('ROC(Receiver Operating Characteristic) and AUC(Area Under Curve)', roc_auc_score(y_test, y_predict_class))
            print('Average Precision Score:', average_precision_score(y_test, y_predict_class))
        except:
            print('ROC AUC and Average Precision not available for multi-class')
        
        prediction = mnb.predict(vec)[0]
        
        # Handle different label formats
        if isinstance(prediction, (int, float)) and prediction in [0, 1]:
            # Binary classification (0/1)
            if prediction == 1:
                return "Positive"
            else:
                return "Negative"
        else:
            # Multi-class classification (string labels)
            return str(prediction)
            
    except Exception as e:
        return f"Error: {str(e)[:50]}"