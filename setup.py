from setuptools import setup, find_packages

setup(
    name="gtsrb-sign-recognition",
    version="1.0.0",
    author="Aya Achi, Anass Ait Lahcen",
    description="GTSRB traffic sign recognition with MobileNetV2",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "tensorflow>=2.16.0,<2.22",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "streamlit>=1.57.0",
        "Pillow>=10.0.0",
        "plotly>=5.17.0",
        "tqdm>=4.66.0",
    ],
    entry_points={
        "console_scripts": [
            "gtsrb-train=training.train:train",
            "gtsrb-evaluate=training.evaluate:evaluate",
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
