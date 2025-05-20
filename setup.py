from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = fh.read().splitlines()

setup(
    name="fraclm",
    version="0.1.0",
    author="Dipankar Sarkar",
    author_email="me@dipankar.name",
    description="Hierarchical Lossy Codebook Model for sequence prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/dipankar/fraclm",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
) 