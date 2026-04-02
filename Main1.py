# ======================= IMPORTS ========================
import os
import pickle
import threading
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from tkinter import *
from tkinter import filedialog
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, roc_curve, auc)
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from keras.utils.np_utils import to_categorical
from keras.models import Sequential, load_model, Model
from keras.callbacks import ModelCheckpoint
from keras.layers import (Dense, Dropout, Activation, Flatten, GlobalAveragePooling2D, BatchNormalization, LSTM, Bidirectional, GRU)
from transformers import BertTokenizer, BertModel
import shap
from sklearn.ensemble import RandomForestClassifier
    

# ======================= GLOBAL VARIABLES ========================
filename = None
text = None
dataset = None

# Pre-trained models & encoders
bert_model = None
tokenizer = None

# For metrics
accuracy = []
precision = []
recall = []
fscore = []
labels = ['Non-Defaulters', 'Defaulters']

# For train/test data
bert_X_train, bert_X_test, bert_y_train, bert_y_test = None, None, None, None
scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test = None, None, None, None
X, Y = None, None  # Added global X and Y

# ======================= FUNCTIONS ========================

def uploadDataset():
    global filename, dataset, text, X, Y
    filename = filedialog.askopenfilename(initialdir='Dataset')
    dataset = pd.read_csv(filename)
    text.delete(1.0, END)
    text.insert(END, dataset.head())

    status_defaulters = ["Charged Off", "Late (31-120 days)", "Late (16-30 days)"]
    status_non_defaulters = ["Fully Paid", "Current"]

    dataset['class_label'] = np.where(
        dataset['loan_status'].isin(status_defaulters), 'Defaulters',
        np.where(dataset['loan_status'].isin(status_non_defaulters), 'Non-Defaulters', 'Other')
    )
    dataset['class_label'] = np.where(
        dataset['loan_status'].isin(status_defaulters) |
        (dataset['num_historical_failed_to_pay'] > 0) |
        dataset['months_since_90d_late'].notna() |
        (dataset['current_accounts_delinq'] > 0),
        'Non-Defaulters',
        'Defaulters',
    )

    # Preparing X and Y
    X = dataset.drop(columns=['loan_status', 'class_label'])
    Y = dataset['class_label'].apply(lambda x: 1 if x == 'Defaulters' else 0)

    # Plot the distribution
    y = dataset['class_label']
    names, count = np.unique(y, return_counts=True)
    plt.figure(figsize=(5,5))
    plt.bar(range(len(names)), count)
    plt.xticks(range(len(names)), names)
    plt.xlabel("Class Labels")
    plt.ylabel("Count")
    plt.title("Class Label Distribution")
    plt.show()

def convert_text_to_bert_vectors():
    global filename, text, bert_model, tokenizer, X
    text.delete(1.0, END)

    if not os.path.exists('model'):
        os.makedirs('model')

    dataset = pd.read_csv(filename)
    if 'class_label' in dataset.columns:
        dataset.drop(['class_label'], axis=1, inplace=True)

    data_array = dataset.values

    if os.path.exists('model/text.npy') and os.path.exists('model/Y.npy'):
        textdata = np.load('model/text.npy', allow_pickle=True)
        Y = np.load('model/Y.npy', allow_pickle=True)
    else:
        textdata = []
        for i in range(len(data_array)):
            row_text = " ".join(str(val).strip() for val in data_array[i] if str(val).strip() and str(val).lower() != 'nan')
            textdata.append(row_text.lower())
        textdata = np.array(textdata)
        np.save('model/text.npy', textdata)
        np.save('model/Y.npy', np.zeros(len(textdata)))  # Dummy Y

    if os.path.exists('model/bert.npy'):
        bert_X = np.load('model/bert.npy')
    else:
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        bert_model = BertModel.from_pretrained('bert-base-uncased')
        bert_model.eval()

        embeddings = []
        for text_item in tqdm(textdata):
            inputs = tokenizer(text_item, return_tensors='pt', truncation=True, padding=True, max_length=512)
            with torch.no_grad():
                outputs = bert_model(**inputs)
                pooled_vector = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
                embeddings.append(pooled_vector)

        bert_X = np.array(embeddings)
        np.save('model/bert.npy', bert_X)

    text.insert(END, f"[INFO] BERT Vectors ready.\n\n{bert_X}")
    return bert_X

def convert_text_to_scratch_vectors():
    global filename, text, X, Y
    text.delete(1.0, END)

    if not os.path.exists('model'):
        os.makedirs('model')

    dataset = pd.read_csv(filename)
    if 'class_label' in dataset.columns:
        dataset.drop(['class_label'], axis=1, inplace=True)

    dataset.fillna(0, inplace=True)

    label_encoders = []
    for column in dataset.columns:
        if dataset[column].dtype == 'object':
            le = LabelEncoder()
            dataset[column] = le.fit_transform(dataset[column].astype(str))
            label_encoders.append((column, le))

    X = MinMaxScaler((0, 1)).fit_transform(dataset.values)
    np.save('model/scratch.npy', X)

    text.insert(END, f"[INFO] Scratch vectors created and saved.\n\n{X}")
    return X

def split_dataset():
    global bert_X_train, bert_X_test, bert_y_train, bert_y_test
    global scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test
    global text, X, Y

    text.delete(1.0, END)
    bert_X = np.load('model/bert.npy')
    scratch_X = np.load('model/scratch.npy')

    bert_X_train, bert_X_test, bert_y_train, bert_y_test = train_test_split(bert_X, Y, test_size=0.2, random_state=42)
    scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test = train_test_split(scratch_X, Y, test_size=0.2, random_state=42)

    text.insert(END, f"80% BERT vector used to train algorithm: {bert_X_train.shape[0]}\n")
    text.insert(END, f"20% BERT vector used to test algorithm : {bert_X_test.shape[0]}\n")
    text.insert(END, f"80% SCRATCH vector used to train algorithm: {scratch_X_train.shape[0]}\n")
    text.insert(END, f"20% SCRATCH vector used to test algorithm : {scratch_X_test.shape[0]}\n")

def calculateMetrics(algorithm, testY, predict):
    text.delete(1.0, END)
    p = precision_score(testY, predict, average='macro') * 100
    r = recall_score(testY, predict, average='macro') * 100
    f = f1_score(testY, predict, average='macro') * 100
    a = accuracy_score(testY, predict) * 100

    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)

    text.insert(END, f"{algorithm} Accuracy: {a:.2f}%\n")
    text.insert(END, f"{algorithm} Precision: {p:.2f}%\n")
    text.insert(END, f"{algorithm} Recall: {r:.2f}%\n")
    text.insert(END, f"{algorithm} F1 Score: {f:.2f}%\n")

    conf_matrix = confusion_matrix(testY, predict)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    sns.heatmap(conf_matrix, annot=True, cmap="viridis", fmt="g", ax=axs[0], xticklabels=labels, yticklabels=labels)
    axs[0].set_title(f"{algorithm} Confusion Matrix")

    random_probs = [0 for _ in range(len(testY))]
    p_fpr, p_tpr, _ = roc_curve(testY, random_probs, pos_label=1)
    ns_fpr, ns_tpr, _ = roc_curve(testY, predict, pos_label=1)

    axs[1].plot(p_fpr, p_tpr, linestyle='--', color='orange', label='True Classes')
    axs[1].plot(ns_fpr, ns_tpr, linestyle='-', label='Predicted Classes')
    axs[1].set_title(f"{algorithm} ROC AUC Curve")
    axs[1].set_xlabel('False Positive Rate')
    axs[1].set_ylabel('True Positive Rate')
    axs[1].legend()

    plt.tight_layout()
    plt.show()


def mlp_classifier_with_bert_vectors():
    global bert_X_train, bert_X_test, bert_y_train, bert_y_test
    # Initialize and Train MLP on BERT vectors
    mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
    mlp.fit(bert_X_train, bert_y_train)
    
    # Predictions
    y_pred = mlp.predict(bert_X_test)
    
    # Metrics Calculation
    calculateMetrics("MLP using BERT Vectors", bert_y_test, y_pred)


    
def mlp_classifier_with_scratch_vectors():
    global scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test
    global text
    
    # Train MLP
    scratch_mlp = MLPClassifier(max_iter=500)
    scratch_mlp.fit(scratch_X_train[0:3000], scratch_y_train[0:3000])
    predict = scratch_mlp.predict(scratch_X_test[0:500])

    # Calculate and display metrics
    calculateMetrics("MLP Using Deep Text Scratch Vector", scratch_y_test[0:500], predict)

def lstm_classifier_using_bert_vectors():
    global bert_X_train, bert_X_test, bert_y_train, bert_y_test
    global text
    
    text.delete(1.0, END)
    
    # Ensure the target labels are categorical for multi-class classification
    bert_y_train = to_categorical(bert_y_train)
    bert_y_test = to_categorical(bert_y_test)

    # Reshaping BERT vectors to fit the LSTM input format
    # Assuming the BERT vectors have shape (samples, features)
    bert_X_train = np.reshape(bert_X_train, (bert_X_train.shape[0], 48, 16))  # Reshape into 3D (samples, time_steps, features)
    bert_X_test = np.reshape(bert_X_test, (bert_X_test.shape[0], 48, 16))

    # Build LSTM model
    lstm_bert = Sequential()
    lstm_bert.add(LSTM(100, input_shape=(bert_X_train.shape[1], bert_X_train.shape[2])))
    lstm_bert.add(Dropout(0.5))  # Add dropout to reduce overfitting
    lstm_bert.add(Dense(100, activation='relu'))
    lstm_bert.add(Dense(bert_y_train.shape[1], activation='softmax'))  # Output layer with softmax for classification
    lstm_bert.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    # Check if model already exists, otherwise train and save it
    if not os.path.exists("model/lstm_bert.hdf5"):
        # Use 'filepath' instead of 'filename' for ModelCheckpoint
        model_checkpoint = ModelCheckpoint(filepath='model/lstm_bert.hdf5', verbose=1, save_best_only=True)
        
        # Fit the model with the training data
        hist = lstm_bert.fit(bert_X_train, bert_y_train, batch_size=32, epochs=15, 
                             validation_data=(bert_X_test, bert_y_test), callbacks=[model_checkpoint])
        
        # Save training history for future analysis
        with open('model/lstm_bert.pkl', 'wb') as f:
            pickle.dump(hist.history, f)
        
        text.insert(END, "LSTM training complete. Model saved to 'model/lstm_bert.hdf5'.\n")
    else:
        # If the model exists, load the weights
        lstm_bert.load_weights("model/lstm_bert.hdf5")
        text.insert(END, "LSTM model loaded from 'model/lstm_bert.hdf5'.\n")
    
    # Perform prediction on the test data
    predict = lstm_bert.predict(bert_X_test)
    
    # Get the predicted class labels
    predicted_classes = np.argmax(predict, axis=1)
    true_classes = np.argmax(bert_y_test, axis=1)
    
    # Calculate and display metrics
    calculateMetrics("LSTM Using BERT Vectors", true_classes, predicted_classes)

def lstm_classifier_using_scratch_vectors():
    global scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test
    global text
    
    text.delete(1.0, END)
    
    # Ensure the target labels are categorical for multi-class classification
    scratch_y_train = to_categorical(scratch_y_train)
    scratch_y_test = to_categorical(scratch_y_test)

    # Reshaping the scratch vectors for LSTM input (samples, time_steps, features)
    scratch_X_train = np.reshape(scratch_X_train, (scratch_X_train.shape[0], scratch_X_train.shape[1], 1))
    scratch_X_test = np.reshape(scratch_X_test, (scratch_X_test.shape[0], scratch_X_test.shape[1], 1))

    # Build LSTM model
    lstm_scratch = Sequential()
    
    # Adding LSTM layer
    lstm_scratch.add(LSTM(100, input_shape=(scratch_X_train.shape[1], scratch_X_train.shape[2]), return_sequences=True))
    lstm_scratch.add(Dropout(0.2))
    
    # Adding Bidirectional GRU layers
    lstm_scratch.add(Bidirectional(GRU(80, return_sequences=True)))
    lstm_scratch.add(Dropout(0.2))
    lstm_scratch.add(Bidirectional(GRU(64)))
    lstm_scratch.add(Dropout(0.2))
    
    # Fully connected layers
    lstm_scratch.add(Dense(100, activation='relu'))
    lstm_scratch.add(Dense(scratch_y_train.shape[1], activation='softmax'))  # Output layer for classification
    
    # Compile the model
    lstm_scratch.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Check if model already exists, otherwise train and save it
    if not os.path.exists("model/lstm_scratch.hdf5"):
        # Use 'filepath' instead of 'filename' for ModelCheckpoint
        model_checkpoint = ModelCheckpoint(filepath='model/lstm_scratch.hdf5', verbose=1, save_best_only=True)
        
        # Fit the model with the training data
        hist = lstm_scratch.fit(scratch_X_train, scratch_y_train, batch_size=32, epochs=15, 
                               validation_data=(scratch_X_test, scratch_y_test), callbacks=[model_checkpoint])
        
        # Save training history for future analysis
        with open('model/lstm_scratch.pkl', 'wb') as f:
            pickle.dump(hist.history, f)
        
        text.insert(END, "LSTM Scratch training complete. Model saved to 'model/lstm_scratch.hdf5'.\n")
    else:
        # If the model exists, load the weights
        lstm_scratch.load_weights("model/lstm_scratch.hdf5")
        text.insert(END, "LSTM Scratch model loaded from 'model/lstm_scratch.hdf5'.\n")
    
    # Perform prediction on the test data
    predict = lstm_scratch.predict(scratch_X_test)
    
    # Get the predicted class labels
    predicted_classes = np.argmax(predict, axis=1)
    true_classes = np.argmax(scratch_y_test, axis=1)
    
    # Calculate and display metrics
    calculateMetrics("LSTM Using Deep Text Scratch Vector", true_classes, predicted_classes)

def display_comparison_graph():
    global accuracy, precision, recall, fscore
    global text
    
    text.delete(1.0, END)
    
    algorithms = ['MLP BERT', 'MLP Scratch', 'LSTM BERT', 'LSTM Scratch']
    
    # Creating a bar graph for comparison
    x = np.arange(len(algorithms))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    rects1 = ax.bar(x - 1.5*width, accuracy, width, label='Accuracy')
    rects2 = ax.bar(x - 0.5*width, precision, width, label='Precision')
    rects3 = ax.bar(x + 0.5*width, recall, width, label='Recall')
    rects4 = ax.bar(x + 1.5*width, fscore, width, label='F1 Score')
    
    ax.set_xlabel('Algorithms')
    ax.set_ylabel('Scores (%)')
    ax.set_title('Comparison of Algorithm Performance Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(algorithms)
    ax.legend()
    
    plt.tight_layout()
    plt.show()
    
    text.insert(END, "Comparison graph displayed successfully.\n")

def display_performance_table():
    global accuracy, precision, recall, fscore
    global text
    
    text.delete(1.0, END)
    
    algorithms = ['MLP BERT', 'MLP Scratch', 'LSTM BERT', 'LSTM Scratch']
    
    # Create a DataFrame for display
    performance_table = pd.DataFrame({
        'Algorithm': algorithms,
        'Accuracy (%)': accuracy,
        'Precision (%)': precision,
        'Recall (%)': recall,
        'F1 Score (%)': fscore
    })
    
    # Display using pandas
    print(performance_table)
    
    text.insert(END, performance_table.to_string(index=False))
    text.insert(END, "\n\nPerformance table displayed successfully.\n")

def explain_with_shap_bar():
    global scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test
    global text, dataset

    text.delete(1.0, END)
    text.insert(END, "Starting SHAP Bar Plot Explanation...\n")

    try:
        # Reshape if needed
        train = scratch_X_train
        test = scratch_X_test
        if len(train.shape) == 3:
            train = np.reshape(train, (train.shape[0], train.shape[1] * train.shape[2]))
            test = np.reshape(test, (test.shape[0], test.shape[1] * test.shape[2]))

        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(train, scratch_y_train)

        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(test)

        # If it's a multi-class classification, you'll have more than one array
        if isinstance(shap_values, list):  # If it's multi-class, shap_values will be a list
            shap_values = shap_values[1]  # Adjust the index if necessary

        # Adjust the shap_values to match the number of features (54 features)
        feature_names = dataset.drop(columns=['loan_status', 'class_label']).columns
        shap_values = shap_values[:, :len(feature_names)]  # Remove the extra feature column

        # Calculate mean absolute SHAP values
        mean_shap = np.abs(shap_values).mean(axis=0)

        # Split the SHAP values into positive and negative parts
        positive_shap_values = np.clip(shap_values, 0, None).mean(axis=0)  # Positive contributions
        negative_shap_values = np.clip(shap_values, None, 0).mean(axis=0)  # Negative contributions

        # Sort the features based on mean SHAP values (positive or negative)
        sorted_idx = np.argsort(mean_shap)[::-1]

        # Sort features and their corresponding SHAP values
        sorted_feature_names = feature_names[sorted_idx]
        sorted_positive_shap_values = positive_shap_values[sorted_idx]
        sorted_negative_shap_values = negative_shap_values[sorted_idx]

        # Two colors alternating for the bar plot
        colors = ['#1f77b4', '#ff7f0e'] * (len(sorted_feature_names) // 2 + 1)
        colors = colors[:len(sorted_feature_names)]

        # Plotting manually with Matplotlib
        plt.figure(figsize=(10, 6))

        # Calculate absolute values for stacking
        positive_values = np.clip(sorted_positive_shap_values, 0, None)
        negative_values = -np.clip(sorted_negative_shap_values, None, 0)  # Make negatives positive for stacking

        # Plot positive SHAP values
        plt.barh(sorted_feature_names, positive_values, color='dodgerblue', height=0.8, label='Non Defaulter')
        
        # Plot negative SHAP values stacked on top of positive
        plt.barh(sorted_feature_names, negative_values, left=positive_values, color='crimson', height=0.8, label='Defaulter')

        # Invert the y-axis to have the most important features on top
        plt.gca().invert_yaxis()
        plt.title('SHAP Feature Importance for Defaulter Prediction', fontsize=16)
        plt.xlabel('Mean SHAP Value', fontsize=14)
        plt.ylabel('Features', fontsize=12)
        plt.legend()
        plt.tight_layout()
        plt.show()

        text.insert(END, "SHAP Bar Plot Explanation Completed.\n")

    except Exception as e:
        text.insert(END, f"[ERROR] {str(e)}\n")

def explain_with_shap_beeswarm():
    global scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test
    global text, dataset

    text.delete(1.0, END)
    text.insert(END, "Starting SHAP Beeswarm Explanation...\n")

    try:
        # Reshape input if 3D (e.g., from CNNs or LSTMs)
        train = scratch_X_train
        test = scratch_X_test
        if len(train.shape) == 3:
            train = np.reshape(train, (train.shape[0], train.shape[1] * train.shape[2]))
            test = np.reshape(test, (test.shape[0], test.shape[1] * test.shape[2]))

        # Train random forest model
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(train, scratch_y_train)

        # Get SHAP values
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(test)

        # Prepare feature names (excluding labels)
        feature_names = dataset.drop(columns=['loan_status', 'class_label']).columns

        # If shap_values is a list (multi-class), use class 1
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        # Handle extra column (TreeExplainer sometimes adds 1)
        if shap_values.shape[1] == test.shape[1] + 1:
            shap_values = shap_values[:, :-1]

        # Align test shape
        test = test[:, :shap_values.shape[1]]

        # Plot SHAP summary with proper layout
        fig, ax = plt.subplots(figsize=(10, 8))  # Create your own figure
        shap.summary_plot(
            shap_values,
            test,
            feature_names=feature_names,
            plot_type="dot",
            color_bar=True,
            max_display=20,
            show=False  # Disable auto-show
        )
        plt.subplots_adjust(left=0.343)  # Fix for Y-axis label clipping
        plt.show()

        text.insert(END, "SHAP Beeswarm Explanation completed successfully.\n")

    except Exception as e:
        text.insert(END, f"An error occurred during SHAP explanation: {str(e)}\n")

def mean_value_feature():
    global scratch_X_train, scratch_X_test, scratch_y_train, scratch_y_test
    global text, dataset

    text.delete(1.0, END)
    text.insert(END, "Starting SHAP Mean Value Feature Importance...\n")

    try:
        train = scratch_X_train
        test = scratch_X_test

        # Reshape if needed
        if len(train.shape) == 3:
            train = np.reshape(train, (train.shape[0], train.shape[1] * train.shape[2]))
            test = np.reshape(test, (test.shape[0], test.shape[1] * test.shape[2]))

        # Train the model
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(train, scratch_y_train)

        # SHAP explanation
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(test)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        if shap_values.shape[1] == test.shape[1] + 1:
            shap_values = shap_values[:, :-1]

        test = test[:, :shap_values.shape[1]]

        mean_shap = np.abs(shap_values).mean(axis=0)

        # ✅ Always get feature names from dataset
        feature_names = dataset.drop(columns=['class_label']).columns.tolist()

        print(len(mean_shap))
        print(len(feature_names))
        if len(feature_names) != len(mean_shap):
            # Emergency fallback
            feature_names = [f"Feature {feature_names}" for i in range(mean_shap.shape[0])]
            text.insert(END, f"Warning: feature names mismatch. Using generic names.\n")

        # Create Explanation
        explanation = shap.Explanation(values=mean_shap, feature_names=feature_names)

        # Plot
        plt.subplots_adjust(left=0.)
        shap.plots.bar(explanation, show=True)

        text.insert(END, "SHAP Mean Value Feature Importance completed successfully.\n")

    except Exception as e:
        text.insert(END, f"An error occurred during SHAP bar plot: {str(e)}\n")

# ======================= GUI ========================
root = Tk()
root.title("Loan Default Prediction GUI")
root.geometry("1150x650")

# Title
label = Label(root, text="Deep Learning Techniques Based predicting credit default/Predicting Bank Loan Defaults")
label.config(font=("Arial", 18), height=3, width=120, bg='black', fg='white')
label.pack()


# Buttons
Button(root, text="Upload Dataset", command=uploadDataset).place(x=50, y=120)
Button(root, text="Convert to BERT Vectors", command=convert_text_to_bert_vectors).place(x=150, y=120)
Button(root, text="Convert to Scratch Vectors", command=convert_text_to_scratch_vectors).place(x=300, y=120)
Button(root, text="Split Dataset", command=split_dataset).place(x=460, y=120)
Button(root, text="Train MLP on BERT Vector", command=mlp_classifier_with_bert_vectors).place(x=540, y=120)
Button(root, text="Train MLP on Scratch Vector", command=mlp_classifier_with_scratch_vectors).place(x=700, y=120)
Button(root, text="Train LSTM on BERT Vectors", command=lstm_classifier_using_bert_vectors).place(x=50, y=160)
Button(root, text="Train LSTM on Scratch Vectors", command=lstm_classifier_using_scratch_vectors).place(x=220, y=160)
Button(root, text="Display Comparison Graph", command=display_comparison_graph).place(x=410, y=160)
Button(root, text="Display Performance Table", command=display_performance_table).place(x=580, y=160)
Button(root, text="Explain Predictions using SHAP", command=explain_with_shap_bar).place(x=50, y=200)
Button(root, text="Shap Beep Swarm plot", command=explain_with_shap_beeswarm).place(x=250, y=200)
Button(root, text="Mean Value Features", command=mean_value_feature).place(x=450, y=200)

# Output Text
text = Text(root, height=20, width=100)
text.place(x=80, y=240)

root.config(bg = '#cdf59f') 
root.mainloop()
