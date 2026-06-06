# nonfig Examples

This directory contains small, runnable examples for the main `nonfig` workflows:
class composition, function hyperparameters, nested function dependencies,
serialization, and generated type stubs.

## Usage

1. **Install dependencies**:
   ```bash
   # Make sure nonfig is installed
   cd /path/to/nonfig
   uv pip install -e .
   ```

2. **Run the ML pipeline example**:
   ```bash
   uv run python examples/ml_pipeline.py
   ```

## Examples

### ml_pipeline.py

A complete machine learning training pipeline demonstrating:
- Nested configurations (Model -> Optimizer)
- Data preprocessing with hyperparameters
- Configuration serialization for experiment tracking
- Hyperparameter search

### nested_functions.py

Demonstrates nesting configurable functions using the unified pattern:
- Using `fn: inner.Type = inner` for nested functions
- Works for both direct calls and Config.make()
- Override nested function parameters via Config
- Serialization of nested function configs

### required_params_example.py

Shows how required `Hyper[...]` parameters are represented in generated Config
classes and `.pyi` stubs.

### demo_*.py

Short focused examples for public functions, constants, callable imports, and
local type aliases. The matching `.pyi` files show the expected output from:

```bash
nonfig-stubgen examples/
```

## Adding More Examples

When adding new examples:
1. Use clear, self-contained code
2. Add docstrings explaining what's demonstrated
3. Include type hints
4. Show the matching CLI or stub-generation command when relevant
5. Update this README
