"""
deploiement_prefect.py
----------------------
Registers the flows of pipeline_prefect.py as Prefect deployments and keeps
running to execute them (this process is the "worker").

Schedules (every day, UTC):
    train     02:00     ml-pipeline-train
    evaluate  03:00     ml-pipeline-evaluate
    all       08:00     ml-pipeline-all

Usage (3 terminals, see the atelier):
    1. prefect server start
    2. python deploiement_prefect.py
    3. prefect deployment run 'all/ml-pipeline-all'
"""

from prefect import serve

from pipeline_prefect import all_flow, evaluate_flow, train_flow


def main():
    """Create the deployments and serve them."""
    serve(
        train_flow.to_deployment(name="ml-pipeline-train", cron="0 2 * * *"),
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", cron="0 3 * * *"),
        all_flow.to_deployment(name="ml-pipeline-all", cron="0 8 * * *"),
    )


if __name__ == "__main__":
    main()
