# Package execution entry point — enables `python -m llm_router`
"""Entry point for package execution via python -m llm_router."""

# Import and invoke the CLI main function
from llm_router.main import main

# Execute the main function when package is run as a module
main()
