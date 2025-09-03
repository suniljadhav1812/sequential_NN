"""
Machine learning model for predicting concentration from intensity data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import logging
from typing import Dict, Tuple, Optional, Any

logger = logging.getLogger(__name__)


class IntensityPredictor:
    """Machine learning model for predicting concentration from intensity data."""
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize the predictor.
        
        Args:
            model_type: Type of model ('random_forest', 'neural_network', 'linear')
        """
        self.model_type = model_type
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.is_trained = False
        self.feature_names = None
        self.target_names = None
        self.training_metrics = {}
        
        # Initialize model based on type
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the ML model based on model_type."""
        if self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'neural_network':
            self.model = MLPRegressor(
                hidden_layer_sizes=(100, 50),
                max_iter=1000,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            )
        elif self.model_type == 'linear':
            self.model = LinearRegression()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              test_size: float = 0.2, 
              perform_cv: bool = True,
              tune_hyperparameters: bool = False) -> Dict[str, Any]:
        """
        Train the model on the provided data.
        
        Args:
            X: Feature matrix (intensity data)
            y: Target values (concentration data)
            test_size: Proportion of data to use for testing
            perform_cv: Whether to perform cross-validation
            tune_hyperparameters: Whether to tune hyperparameters
            
        Returns:
            Dictionary containing training metrics and results
        """
        logger.info(f"Training {self.model_type} model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)
        
        # Scale targets if multi-output or if using neural network
        if len(y.shape) > 1 or self.model_type == 'neural_network':
            y_train_scaled = self.scaler_y.fit_transform(y_train.reshape(-1, 1) if len(y.shape) == 1 else y_train)
            y_test_scaled = self.scaler_y.transform(y_test.reshape(-1, 1) if len(y.shape) == 1 else y_test)
        else:
            y_train_scaled = y_train
            y_test_scaled = y_test
        
        # Hyperparameter tuning if requested
        if tune_hyperparameters:
            self._tune_hyperparameters(X_train_scaled, y_train_scaled)
        
        # Train model
        if len(y_train_scaled.shape) > 1 and y_train_scaled.shape[1] == 1:
            y_train_scaled = y_train_scaled.ravel()
        
        self.model.fit(X_train_scaled, y_train_scaled)
        self.is_trained = True
        
        # Make predictions
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        # Inverse transform predictions if needed
        if len(y.shape) > 1 or self.model_type == 'neural_network':
            if len(y_pred_train.shape) == 1:
                y_pred_train = y_pred_train.reshape(-1, 1)
                y_pred_test = y_pred_test.reshape(-1, 1)
            
            y_pred_train = self.scaler_y.inverse_transform(y_pred_train)
            y_pred_test = self.scaler_y.inverse_transform(y_pred_test)
            
            if len(y.shape) == 1:
                y_pred_train = y_pred_train.ravel()
                y_pred_test = y_pred_test.ravel()
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_train, y_pred_train, y_test, y_pred_test)
        
        # Cross-validation if requested
        if perform_cv:
            cv_scores = self._perform_cross_validation(X_train_scaled, y_train_scaled)
            metrics['cv_scores'] = cv_scores
        
        self.training_metrics = metrics
        
        logger.info(f"Training completed. Test R²: {metrics['test_r2']:.3f}")
        
        return metrics
    
    def _tune_hyperparameters(self, X: np.ndarray, y: np.ndarray):
        """Tune hyperparameters using grid search."""
        logger.info("Tuning hyperparameters...")
        
        if self.model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            }
        elif self.model_type == 'neural_network':
            param_grid = {
                'hidden_layer_sizes': [(50,), (100,), (100, 50), (150, 100, 50)],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate_init': [0.001, 0.01, 0.1]
            }
        else:
            return  # No hyperparameters to tune for linear regression
        
        grid_search = GridSearchCV(
            self.model, param_grid, cv=5, 
            scoring='neg_mean_squared_error', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X, y)
        self.model = grid_search.best_estimator_
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
    
    def _calculate_metrics(self, y_train_true, y_train_pred, y_test_true, y_test_pred) -> Dict[str, float]:
        """Calculate performance metrics."""
        metrics = {}
        
        # Training metrics
        metrics['train_mse'] = mean_squared_error(y_train_true, y_train_pred)
        metrics['train_rmse'] = np.sqrt(metrics['train_mse'])
        metrics['train_mae'] = mean_absolute_error(y_train_true, y_train_pred)
        metrics['train_r2'] = r2_score(y_train_true, y_train_pred)
        
        # Test metrics
        metrics['test_mse'] = mean_squared_error(y_test_true, y_test_pred)
        metrics['test_rmse'] = np.sqrt(metrics['test_mse'])
        metrics['test_mae'] = mean_absolute_error(y_test_true, y_test_pred)
        metrics['test_r2'] = r2_score(y_test_true, y_test_pred)
        
        return metrics
    
    def _perform_cross_validation(self, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Dict[str, np.ndarray]:
        """Perform cross-validation."""
        cv_scores = {}
        
        cv_scores['r2'] = cross_val_score(self.model, X, y, cv=cv, scoring='r2')
        cv_scores['neg_mse'] = cross_val_score(self.model, X, y, cv=cv, scoring='neg_mean_squared_error')
        cv_scores['neg_mae'] = cross_val_score(self.model, X, y, cv=cv, scoring='neg_mean_absolute_error')
        
        logger.info(f"CV R² scores: {cv_scores['r2'].mean():.3f} ± {cv_scores['r2'].std():.3f}")
        
        return cv_scores
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix (intensity data)
            
        Returns:
            Predicted concentration values
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Scale features
        X_scaled = self.scaler_X.transform(X)
        
        # Make predictions
        predictions = self.model.predict(X_scaled)
        
        # Inverse transform if needed
        if len(predictions.shape) > 1 or self.model_type == 'neural_network':
            if len(predictions.shape) == 1:
                predictions = predictions.reshape(-1, 1)
            predictions = self.scaler_y.inverse_transform(predictions)
            if len(predictions.shape) > 1 and predictions.shape[1] == 1:
                predictions = predictions.ravel()
        
        return predictions
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance if available for the model type."""
        if not self.is_trained:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        else:
            return None
    
    def save_model(self, filepath: str):
        """Save the trained model to disk."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'target_names': self.target_names,
            'training_metrics': self.training_metrics
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model from disk."""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler_X = model_data['scaler_X']
        self.scaler_y = model_data['scaler_y']
        self.model_type = model_data['model_type']
        self.feature_names = model_data.get('feature_names')
        self.target_names = model_data.get('target_names')
        self.training_metrics = model_data.get('training_metrics', {})
        self.is_trained = True
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model."""
        info = {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'training_metrics': self.training_metrics
        }
        
        if self.is_trained and hasattr(self.model, 'get_params'):
            info['model_params'] = self.model.get_params()
        
        return info


class MultiElementPredictor:
    """Predictor for multiple elements simultaneously."""
    
    def __init__(self, model_type: str = 'random_forest'):
        self.model_type = model_type
        self.element_models = {}
        self.elements = []
        self.is_trained = False
    
    def train(self, X: np.ndarray, y: pd.DataFrame, **kwargs) -> Dict[str, Dict]:
        """
        Train separate models for each element.
        
        Args:
            X: Feature matrix (intensity data)
            y: Target DataFrame with elements as columns
            **kwargs: Additional arguments passed to individual model training
            
        Returns:
            Dictionary containing metrics for each element
        """
        self.elements = list(y.columns)
        all_metrics = {}
        
        logger.info(f"Training models for {len(self.elements)} elements...")
        
        for element in self.elements:
            logger.info(f"Training model for element: {element}")
            
            # Create model for this element
            model = IntensityPredictor(model_type=self.model_type)
            
            # Get clean data for this element
            y_element = y[element].values
            mask = ~(np.isnan(X).any(axis=1) | np.isnan(y_element))
            X_clean = X[mask]
            y_clean = y_element[mask]
            
            # Train model
            metrics = model.train(X_clean, y_clean, **kwargs)
            
            # Store model and metrics
            self.element_models[element] = model
            all_metrics[element] = metrics
        
        self.is_trained = True
        logger.info("Multi-element training completed")
        
        return all_metrics
    
    def predict(self, X: np.ndarray) -> pd.DataFrame:
        """
        Predict concentrations for all elements.
        
        Args:
            X: Feature matrix (intensity data)
            
        Returns:
            DataFrame with predicted concentrations for each element
        """
        if not self.is_trained:
            raise ValueError("Models must be trained before making predictions")
        
        predictions = {}
        
        for element, model in self.element_models.items():
            predictions[element] = model.predict(X)
        
        return pd.DataFrame(predictions)
    
    def save_models(self, base_filepath: str):
        """Save all element models."""
        if not self.is_trained:
            raise ValueError("Models must be trained before saving")
        
        for element, model in self.element_models.items():
            element_filepath = f"{base_filepath}_{element}.joblib"
            model.save_model(element_filepath)
        
        # Save metadata
        metadata = {
            'model_type': self.model_type,
            'elements': self.elements,
            'is_trained': self.is_trained
        }
        joblib.dump(metadata, f"{base_filepath}_metadata.joblib")
        
        logger.info(f"All models saved with base path: {base_filepath}")
    
    def load_models(self, base_filepath: str):
        """Load all element models."""
        # Load metadata
        metadata = joblib.load(f"{base_filepath}_metadata.joblib")
        self.model_type = metadata['model_type']
        self.elements = metadata['elements']
        
        # Load individual models
        self.element_models = {}
        for element in self.elements:
            element_filepath = f"{base_filepath}_{element}.joblib"
            model = IntensityPredictor(model_type=self.model_type)
            model.load_model(element_filepath)
            self.element_models[element] = model
        
        self.is_trained = True
        logger.info(f"All models loaded from base path: {base_filepath}")
    
    def get_element_metrics(self) -> Dict[str, Dict]:
        """Get training metrics for all elements."""
        if not self.is_trained:
            return {}
        
        return {element: model.training_metrics 
                for element, model in self.element_models.items()}
    
    def get_feature_importance(self, element: str) -> Optional[np.ndarray]:
        """Get feature importance for a specific element."""
        if element not in self.element_models:
            return None
        
        return self.element_models[element].get_feature_importance()


def compare_models(X: np.ndarray, y: np.ndarray, 
                   model_types: list = ['linear', 'random_forest', 'neural_network']) -> pd.DataFrame:
    """
    Compare performance of different model types.
    
    Args:
        X: Feature matrix
        y: Target values
        model_types: List of model types to compare
        
    Returns:
        DataFrame with comparison metrics
    """
    results = []
    
    for model_type in model_types:
        logger.info(f"Evaluating {model_type} model...")
        
        try:
            model = IntensityPredictor(model_type=model_type)
            metrics = model.train(X, y, perform_cv=True, tune_hyperparameters=False)
            
            result = {
                'model_type': model_type,
                'test_r2': metrics['test_r2'],
                'test_rmse': metrics['test_rmse'],
                'test_mae': metrics['test_mae'],
                'cv_r2_mean': metrics['cv_scores']['r2'].mean(),
                'cv_r2_std': metrics['cv_scores']['r2'].std()
            }
            results.append(result)
            
        except Exception as e:
            logger.error(f"Error evaluating {model_type}: {str(e)}")
            continue
    
    return pd.DataFrame(results)
