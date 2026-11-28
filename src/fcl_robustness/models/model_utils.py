"""Model factory for the two MLPs evaluated in the paper."""

from sklearn.neural_network import MLPClassifier, MLPRegressor

from fcl_robustness.config import MainConfig
from fcl_robustness.constants import FAULT_TARGET_TASK_TYPE


def create_model_from_name(config: MainConfig):
    """
    Instantiate the estimator for ``config.model.model_name``.

    - ``mlp_classifier`` (fault classification): scikit-learn ``MLPClassifier`` defaults
      with ``random_state = training.random_state``, as used for the paper's runs.
    - ``mlp_regressor`` (fault localization): hyperparameters from ``config/model``.

    Raises:
        ValueError: For an unknown fault target, or a model that does not fit the task.
    """
    model_name = config.model.model_name.lower()
    fault_target = config.training.fault_target

    task_type = FAULT_TARGET_TASK_TYPE.get(fault_target)
    if task_type is None:
        raise ValueError(f"Unknown fault_target '{fault_target}' - cannot determine task type.")

    if task_type == "classification" and model_name == "mlp_classifier":
        return MLPClassifier(
            random_state=config.training.random_state, verbose=config.model.get("verbose", False)
        )

    if task_type == "localization" and model_name == "mlp_regressor":
        return MLPRegressor(
            hidden_layer_sizes=list(config.model.hidden_layer_sizes),
            activation=config.model.activation,
            solver=config.model.solver,
            learning_rate_init=config.model.learning_rate_init,
            max_iter=config.model.max_iter,
            early_stopping=config.model.early_stopping,
            n_iter_no_change=config.model.n_iter_no_change,
            validation_fraction=config.model.validation_fraction,
            random_state=config.model.random_state,
            verbose=config.model.get("verbose", False),
        )

    raise ValueError(f"Unsupported model '{model_name}' for task type '{task_type}'.")
