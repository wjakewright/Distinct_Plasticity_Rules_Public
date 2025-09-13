from setuptools import find_packages, setup


def readme():
    with open("README.md") as f:
        return f.read()


setup(
    name="Distinct_Synaptic_Plasticity_Rules",
    version="0.0.1",
    description="Code associated with Wright et al., 2024",
    long_description=readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/wjakewright/Distinct_Synaptic_Plasticity_Rules",
    author="William (Jake) Wright",
    license="",
    packages=find_packages(),
)
