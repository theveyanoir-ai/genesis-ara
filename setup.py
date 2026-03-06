from setuptools import setup, find_packages

setup(
    name='ara',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'anthropic',
        'click',
        'requests',
    ],
    entry_points={
        'console_scripts': [
            'run_ara=run_ara:main',
        ],
    },
)