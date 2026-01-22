import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
from joblib import dump, load
import lightgbm as lgb
import shap  # For explainable AI
import dice_ml  # For counterfactual analysis

class GridBrain:
    def __init__(self):
        self.model = None
        self.accuracy = 0.0
        self.model_path = "grid_model.joblib"

        # Try to load a pre-trained model if available
        if os.path.exists(self.model_path):
            try:
                self.model = load(self.model_path)
                print(f"Loaded model from {self.model_path}")
            except Exception as e:
                print(f"Failed to load model: {e}")

    def train(self):
        # 1. LOAD the dataset you just made
        csv_file = "real_field_data.csv"
        
        if not os.path.exists(csv_file):
            print(f"Error: '{csv_file}' not found! Run create_dataset.py first.")
            return

        print(f"Loading data from {csv_file}...")
        df = pd.read_csv(csv_file)
        
        # 2. Prepare Inputs (X) and Answers (y)
        X = df[['Voltage', 'Current', 'Harmonics', 'DWT_Energy']]
        y = df['Status']
        
        # 3. Train the Ensemble
        # We split 80% for training, 20% for validation
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        clf1 = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=50)
        clf2 = RandomForestClassifier(n_estimators=50)
        clf3 = lgb.LGBMClassifier(n_estimators=50, verbosity=-1)
        
        self.model = VotingClassifier(estimators=[
            ('xgb', clf1), 
            ('rf', clf2),
            ('lgb', clf3)
        ], voting='soft')
        
        self.model.fit(X_train, y_train)
        
        # 4. Validate
        preds = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, preds)
        # Persist the trained model for fast loading in the dashboard
        try:
            dump(self.model, self.model_path)
            print(f" Model saved to {self.model_path}")
        except Exception as e:
            print(f" Failed to save model: {e}")
        print(f"Training Complete. Model Accuracy: {self.accuracy*100:.2f}%")

    def predict_fault(self, v, i, h, dwt=50.0):  # Added DWT parameter with default
        if self.model is None:
            # If no model is loaded, train a new one (and save it)
            self.train()
            
        input_data = pd.DataFrame([[v, i, h, dwt]], columns=['Voltage', 'Current', 'Harmonics', 'DWT_Energy'])
        pred = self.model.predict(input_data)[0]
        prob = self.model.predict_proba(input_data)[0][1]
        
        reason = "System Stable"
        if pred == 1:
            if v < 0.90: reason = "Voltage Sag Detected"
            elif h > 0.10: reason = "High Harmonic Distortion"
            elif dwt > 60: reason = "Abnormal DWT Energy"
            else: reason = "Complex Anomaly"
            
        return pred, prob, reason

    # Layer 2: Explainable AI using SHAP
    def explain_prediction(self, v, i, h, dwt=50.0):
        """
        Uses SHAP to explain why the model made a specific prediction.
        Returns feature importance for the given input.
        """
        if self.model is None:
            return {"error": "Model not loaded"}
        
        # Prepare input data
        input_data = pd.DataFrame([[v, i, h, dwt]], columns=['Voltage', 'Current', 'Harmonics', 'DWT_Energy'])
        
        # Use XGBoost explainer (can be extended to ensemble)
        explainer = shap.TreeExplainer(self.model.named_estimators_['xgb'])
        shap_values = explainer.shap_values(input_data)
        
        # Get feature contributions
        feature_importance = {
            'Voltage': shap_values[0][0],
            'Current': shap_values[0][1],
            'Harmonics': shap_values[0][2],
            'DWT_Energy': shap_values[0][3]
        }
        
        return feature_importance

    # Layer 3: Counterfactual Analysis using DiCE
    def generate_advice(self, v, i, h, dwt=50.0):
        """
        Uses DiCE to generate counterfactuals: What changes would fix the fault?
        Returns suggested adjustments to input parameters.
        """
        if self.model is None:
            return {"error": "Model not loaded"}
        
        try:
            # Load dataset for DiCE
            df = pd.read_csv('real_field_data.csv')
            
            # Define DiCE data and model
            d = dice_ml.Data(dataframe=df, continuous_features=['Voltage', 'Current', 'Harmonics', 'DWT_Energy'], outcome_name='Status')
            m = dice_ml.Model(model=self.model, backend="sklearn")
            exp = dice_ml.Dice(d, m)
            
            # Query instance (current faulty input)
            query_instance = pd.DataFrame([[v, i, h, dwt]], columns=['Voltage', 'Current', 'Harmonics', 'DWT_Energy'])
            
            # Generate counterfactual (desired class: 0 = normal)
            dice_exp = exp.generate_counterfactuals(query_instance, total_CFs=1, desired_class=0)
            
            if dice_exp.cf_examples_list[0].final_cfs_df.empty:
                return {"advice": "No feasible adjustment found to resolve fault."}
            
            # Extract the counterfactual
            cf = dice_exp.cf_examples_list[0].final_cfs_df.iloc[0]
            advice = {
                "advice": f"To resolve the fault, adjust parameters to:",
                "Voltage": round(cf['Voltage'], 3),
                "Current": round(cf['Current'], 3),
                "Harmonics": round(cf['Harmonics'], 3),
                "DWT_Energy": round(cf['DWT_Energy'], 3)
            }
            
            return advice
        
        except Exception as e:
            return {"error": f"Counterfactual generation failed: {str(e)}"}

if __name__ == "__main__":
    brain = GridBrain()
    # Only train if no pre-trained model exists
    if brain.model is None:
        brain.train()

    # Run a test
    status, prob, reason = brain.predict_fault(0.85, 0.6, 0.15, 70.0)

    print(f"\nTest Result: {status}")
    print(f"Confidence:  {prob*100:.2f}%")
    print(f"Reason:      {reason}")
    
    # Test explanations
    explanation = brain.explain_prediction(0.85, 0.6, 0.15, 70.0)
    print(f"SHAP Explanation: {explanation}")
    
    # Test advice
    advice = brain.generate_advice(0.85, 0.6, 0.15, 70.0)
    print(f"Counterfactual Advice: {advice}")