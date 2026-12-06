# Contributing to Toxic Comment Classifier

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Code of Conduct

This project adheres to a code of conduct that all contributors are expected to follow:

- Be respectful and inclusive
- Welcome newcomers and help them get started
- Focus on what is best for the community
- Show empathy towards other community members

## How to Contribute

### Reporting Bugs

Before creating a bug report:
1. Check the [existing issues](https://github.com/Sora1o1/Toxic-Comment-Classifier/issues)
2. Update to the latest version to see if the issue persists

When reporting a bug, include:
- **Description**: Clear description of the issue
- **Steps to Reproduce**: Detailed steps to reproduce the behavior
- **Expected Behavior**: What you expected to happen
- **Actual Behavior**: What actually happened
- **Environment**: OS, Python version, relevant package versions
- **Logs**: Any relevant error messages or logs

### Suggesting Enhancements

Enhancement suggestions are welcome! Include:
- **Use Case**: Why is this enhancement needed?
- **Proposed Solution**: How should it work?
- **Alternatives**: Other solutions you've considered
- **Additional Context**: Any other relevant information

### Pull Requests

1. **Fork the Repository**
   ```bash
   git clone https://github.com/Sora1o1/Toxic-Comment-Classifier.git
   cd Toxic-Comment-Classifier
   ```

2. **Create a Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Changes**
   - Write clean, readable code
   - Follow the existing code style
   - Add tests for new features
   - Update documentation as needed

4. **Test Your Changes**
   ```bash
   # Run tests
   pytest tests/ -v
   
   # Check coverage
   pytest tests/ --cov=src --cov-report=term
   
   # Lint code
   flake8 src/ api/ web_app/
   
   # Format code
   black src/ api/ web_app/
   isort src/ api/ web_app/
   ```

5. **Commit Changes**
   ```bash
   git add .
   git commit -m "Add feature: brief description"
   ```
   
   Follow [Conventional Commits](https://www.conventionalcommits.org/):
   - `feat:` New feature
   - `fix:` Bug fix
   - `docs:` Documentation changes
   - `style:` Code style changes (formatting)
   - `refactor:` Code refactoring
   - `test:` Adding tests
   - `chore:` Maintenance tasks

6. **Push and Create Pull Request**
   ```bash
   git push origin feature/your-feature-name
   ```
   
   Then create a pull request on GitHub.

## Development Setup

### Prerequisites
- Python 3.9+
- pip or conda
- Git

### Setup Steps

```bash
# Clone your fork
git clone https://github.com/Sora1o1/Toxic-Comment-Classifier.git
cd Toxic-Comment-Classifier

# Add upstream remote
git remote add upstream https://github.com/Sora1o1/Toxic-Comment-Classifier.git

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Install development dependencies
pip install pytest pytest-cov black flake8 isort

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

## Code Style

### Python Style Guide

- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use [Black](https://github.com/psf/black) for formatting (line length: 100)
- Use [isort](https://pycqa.github.io/isort/) for import sorting
- Use type hints where appropriate
- Write docstrings for all public functions/classes (Google style)

### Example Function

```python
def classify_comment(
    text: str,
    model: TransformerClassifier,
    threshold: float = 0.5,
) -> Dict[str, int]:
    """
    Classify a comment for toxicity.
    
    Args:
        text: The comment text to classify.
        model: Trained classifier model.
        threshold: Classification threshold (default: 0.5).
        
    Returns:
        Dictionary mapping label names to binary predictions.
        
    Raises:
        ValueError: If text is empty or None.
    """
    if not text:
        raise ValueError("Text cannot be empty")
    
    probabilities = model.predict_proba([text])[0]
    return {
        label: int(prob >= threshold)
        for label, prob in zip(LABEL_NAMES, probabilities)
    }
```

## Testing Guidelines

### Writing Tests

- Place tests in `tests/` directory
- Mirror the `src/` structure in tests
- Name test files with `test_` prefix
- Name test functions with `test_` prefix
- Use fixtures for common setup
- Aim for >85% code coverage

### Example Test

```python
import pytest
from src.preprocessing import TextCleaner

class TestTextCleaner:
    def test_basic_cleaning(self):
        """Test basic text cleaning functionality."""
        cleaner = TextCleaner(lowercase=True)
        result = cleaner.clean("Hello World!")
        assert result == "hello world!"
    
    def test_empty_text(self):
        """Test handling of empty text."""
        cleaner = TextCleaner()
        result = cleaner.clean("")
        assert result == ""
```

## Documentation

### Docstring Format (Google Style)

```python
def function_name(arg1: str, arg2: int = 0) -> bool:
    """
    Brief description of the function.
    
    Longer description if needed. Can span
    multiple lines.
    
    Args:
        arg1: Description of arg1.
        arg2: Description of arg2 (default: 0).
        
    Returns:
        Description of return value.
        
    Raises:
        ValueError: Description of when this error occurs.
        
    Example:
        >>> result = function_name("test", 5)
        >>> print(result)
        True
    """
    pass
```

### Updating Documentation

- Update README.md if adding major features
- Add docstrings to new functions/classes
- Update ARCHITECTURE.md if changing system design
- Add examples to GETTING_STARTED.md if needed

## Project Structure

```
toxic-comment-classifier/
├── src/                    # Source code
│   ├── models/            # ML models
│   ├── preprocessing/     # Data preprocessing
│   ├── evaluation/        # Evaluation metrics
│   └── explainability/    # Model explainability
├── api/                   # FastAPI application
├── web_app/              # Streamlit web UI
├── tests/                # Test suite
├── configs/              # Configuration files
├── docs/                 # Documentation
└── notebooks/            # Jupyter notebooks
```

## Commit Message Guidelines

### Format

```
<type>(<scope>): <subject>

<body>

<footer>
```

### Types
- **feat**: New feature
- **fix**: Bug fix
- **docs**: Documentation only
- **style**: Code style (formatting, missing semicolons, etc.)
- **refactor**: Code refactoring
- **test**: Adding tests
- **chore**: Maintenance

### Examples

```
feat(api): add batch prediction endpoint

Add new endpoint for processing multiple comments at once.
Includes rate limiting and input validation.

Closes #123
```

```
fix(preprocessing): handle empty text inputs

Previously crashed on empty strings. Now returns empty string.

Fixes #456
```

## Review Process

### What We Look For

1. **Correctness**: Does it work as intended?
2. **Tests**: Are there tests? Do they pass?
3. **Code Quality**: Is it readable and maintainable?
4. **Documentation**: Are changes documented?
5. **Style**: Does it follow project conventions?

### After Submission

- Address reviewer feedback promptly
- Keep PR focused on one feature/fix
- Update PR based on discussion
- Be patient - reviews take time!

## Community

### Getting Help

- **GitHub Issues**: For bugs and features
- **Discussions**: For questions and ideas
- **Repository**: https://github.com/Sora1o1/Toxic-Comment-Classifier

### Recognition

Contributors are recognized in:
- README.md contributors section
- Release notes
- Project acknowledgments

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Questions?

Don't hesitate to ask! Open an issue or reach out directly.

---

Thank you for contributing to making online communities safer! 🛡️
