# Contributing to Selective Self-Attention

Thank you for your interest in contributing to Selective Self-Attention (SSA)! This guide will help you get started with contributing to the project.

## 🚀 Quick Start

1. **Fork** the repository on GitHub
2. **Clone** your fork locally:
   ```bash
   git clone https://github.com/yourusername/selective-self-attention.git
   cd selective-self-attention
   ```
3. **Set up** the development environment:
   ```bash
   pip install -e ".[dev]"
   ```
4. **Create** a feature branch:
   ```bash
   git checkout -b feature/amazing-feature
   ```
5. **Make** your changes
6. **Test** your changes:
   ```bash
   python -m pytest tests/
   ```
7. **Commit** your changes:
   ```bash
   git commit -m 'Add amazing feature'
   ```
8. **Push** to your branch:
   ```bash
   git push origin feature/amazing-feature
   ```
9. **Open** a Pull Request

## 📝 Development Guidelines

### Code Style
- Follow [PEP 8](https://www.python.org/dev/pep-0008/) style guidelines
- Use type hints for function signatures
- Write docstrings for all public functions and classes
- Use descriptive variable names

### Testing
- Write tests for all new functionality
- Run the full test suite before submitting PRs:
  ```bash
  python -m pytest tests/
  ```
- Ensure all tests pass and maintain 90%+ code coverage

### Documentation
- Update docstrings for any modified functions
- Add examples for new features
- Update the README if adding new functionality

## 🔧 Development Setup

### Prerequisites
- Python 3.8+
- PyTorch 1.9+
- CUDA (optional, for GPU support)

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/selective-self-attention.git
cd selective-self-attention

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in development mode with dev dependencies
pip install -e ".[dev]"
```

### Running Tests
```bash
# Run all tests
python -m pytest

# Run specific test file
python -m pytest tests/test_ssa_basic.py

# Run with coverage
python -m pytest --cov=src --cov-report=html
```

### Code Formatting
```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint code
flake8 src/ tests/
```

## 📁 Project Structure

```
selective-self-attention/
├── src/                          # Source code
│   ├── models/                   # Model implementations
│   │   ├── ssa_transformer.py    # Main SSA transformer
│   │   ├── modules.py            # Attention layers
│   │   └── embeddings.py         # Positional encodings
│   ├── algorithms/               # Core algorithms
│   ├── losses/                   # Loss functions
│   └── utils/                    # Utilities
├── tests/                        # Test files
├── examples/                     # Usage examples
├── configs/                      # Configuration files
├── comfyui_ssa_node/             # ComfyUI integration
├── scripts/                      # Training/evaluation scripts
├── docs/                         # Documentation
└── .github/                      # GitHub workflows
```

## 🔬 Research Contributions

### Proposing New Features
- **Theoretical contributions**: If proposing new attention mechanisms, include theoretical analysis
- **Empirical validation**: Provide experimental results comparing with baselines
- **Ablation studies**: Show the impact of different components
- **Efficiency analysis**: Report computational and memory requirements

### Experimental Setup
- Use standard benchmarks (WikiText, Lambada, etc.)
- Compare against multiple baselines
- Report statistical significance
- Include hyperparameter sensitivity analysis

## 🎯 Pull Request Guidelines

### PR Title
Use clear, descriptive titles:
- ✅ `Add key temperature scaling support`
- ✅ `Fix parameter counting bug in model stats`
- ❌ `Update`

### PR Description
Include the following sections:
1. **Summary**: What does this PR do?
2. **Motivation**: Why is this change needed?
3. **Changes**: What files were modified?
4. **Testing**: How was this tested?
5. **Performance**: Any performance implications?

### Code Changes
- Keep PRs focused on a single feature or bug fix
- Include tests for new functionality
- Update documentation as needed
- Ensure backward compatibility

## 📊 Performance Benchmarks

When contributing performance improvements:

1. **Baseline comparison**: Compare against standard attention
2. **Multiple models**: Test on GPT-2, Pythia, Llama variants
3. **Different tasks**: Language modeling, downstream tasks
4. **Hardware**: Report GPU/CPU performance
5. **Memory usage**: Include VRAM and RAM requirements

### Example Benchmark Format
```python
# Benchmark results
Model: GPT-2 Small
Task: WikiText-103 perplexity
Baseline: 36.503 PPL
SSA: 34.618 PPL (+5.2% improvement)
Inference time: 0.85x (15% faster)
Memory usage: 0.65x (35% reduction)
```

## 🐛 Bug Reports

### Reporting Issues
- Use the GitHub Issues template
- Include minimal reproducible example
- Specify your environment (Python version, PyTorch version, GPU)
- Include error messages and stack traces

### Bug Fix PRs
- Follow the same guidelines as feature PRs
- Include a test that reproduces the bug
- Verify the fix resolves the issue

## 🤝 Community Guidelines

### Code of Conduct
- Be respectful and inclusive
- Focus on technical discussions
- Help other contributors

### Communication
- Use GitHub Issues for bug reports and feature requests
- Use GitHub Discussions for general questions
- Be responsive to code review feedback

## 📄 License

By contributing to this project, you agree that your contributions will be licensed under the same license as the original project (MIT License).

## 🙏 Acknowledgments

Thank you for contributing to Selective Self-Attention! Your contributions help advance AI research and make cutting-edge techniques accessible to the community.

---

*Made with ❤️ by the research community*
