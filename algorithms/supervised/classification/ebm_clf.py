"""Optional Explainable Boosting classifier with fold-local validation disabled."""
ALGORITHM = {"id":"ebm_clf","name":"Explainable Boosting Classifier","description":"InterpretML ExplainableBoostingClassifier with internal validation and callbacks disabled; inspection uses retained fitted terms.","learning_paradigm":"supervised","task_type":"classification","optional_dependencies":["interpret-core"],"default_parameters":{"max_rounds":500,"outer_bags":4,"learning_rate":0.015,"max_bins":256,"interactions":0,"random_state":42},"parameter_schema":{"max_rounds":{"type":"integer","minimum":1,"maximum":5000},"outer_bags":{"type":"integer","minimum":1,"maximum":8},"learning_rate":{"type":"number","minimum":0.000001,"maximum":1},"max_bins":{"type":"integer","minimum":16,"maximum":512},"interactions":{"type":"integer","minimum":0,"maximum":20},"random_state":{"type":"integer","minimum":0}}}

def create_estimator(parameters):
    from interpret.glassbox import ExplainableBoostingClassifier
    params=dict(parameters); params.update(validation_size=0,early_stopping_rounds=0,callback=None,n_jobs=1)
    return ExplainableBoostingClassifier(**params)
