# Add lines here
# TODO: Address all TODOs and remove all explanatory comments
"""TODO: Add a description here."""


import json
import os

import datasets


_CITATION = """\
@article{liang2023gpt,
    title={GPT detectors are biased against non-native English writers}, 
    author={Weixin Liang and Mert Yuksekgonul and Yining Mao and Eric Wu and James Zou},
    year={2023},
    eprint={2304.02819},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
"""

# You can copy an official description
_DESCRIPTION = """\
The data folders contain the human-written and AI-generated datasets used in our study. Each subfolder contains a name.json file, which provides the metadata, and a data.json file, which contains the text samples.
"""

_HOMEPAGE = "https://github.com/Weixin-Liang/ChatGPT-Detector-Bias"

# TODO: Add the licence for the dataset here if you can find it
_LICENSE = ""

# TODO: Add link to the official dataset URLs here
# The HuggingFace Datasets library doesn't host the datasets but only points to the original files.
# This can be an arbitrary nested dict/list of URLs (see below in `_split_generators` method)
_URLS = {
    "DetectionTest": "https://huggingface.co/datasets/WxWx/ChatGPT-Detector-Bias/raw/main/all_data.json"
}


class ChatGPTDetectorConfig(datasets.BuilderConfig):
    """BuilderConfig for SQUAD."""

    def __init__(self, **kwargs):
        """BuilderConfig for ChatGPTDetectorConfig.
        Args:
          **kwargs: keyword arguments forwarded to super.
        """
        super(ChatGPTDetectorConfig, self).__init__(**kwargs)


# TODO: Name of the dataset usually matches the script name with CamelCase instead of snake_case
class ChatGPTDetectorBias(datasets.GeneratorBasedBuilder):
    """TODO: Short description of my dataset."""

    VERSION = datasets.Version("1.1.0")

    # This is an example of a dataset with multiple configurations.
    # If you don't want/need to define several sub-sets in your dataset,
    # just remove the BUILDER_CONFIG_CLASS and the BUILDER_CONFIGS attributes.

    # If you need to make complex sub-parts in the datasets with configurable options
    # You can create your own builder configuration class to store attribute, inheriting from datasets.BuilderConfig
    # BUILDER_CONFIG_CLASS = MyBuilderConfig

    # You will be able to load one or the other configurations in the following list with
    # data = datasets.load_dataset('my_dataset', 'first_domain')
    # data = datasets.load_dataset('my_dataset', 'second_domain')
    BUILDER_CONFIG_CLASS = ChatGPTDetectorConfig
    BUILDER_CONFIGS = [
        ChatGPTDetectorConfig(name="DetectionTest"),
    ]


    def _info(self):
        features = datasets.Features(
            {
                "text": datasets.Value("string"),
                "domain": datasets.Value("string"),
                "name": datasets.Value("string"),
                "kind": datasets.Value("string"),
                "model": datasets.Value("string"),
            }
        )
        
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=features, 
            homepage=_HOMEPAGE,
            license=_LICENSE,
            citation=_CITATION,
        )

    def _split_generators(self, dl_manager):
        # TODO: This method is tasked with downloading/extracting the data and defining the splits depending on the configuration
        # If several configurations are possible (listed in BUILDER_CONFIGS), the configuration selected by the user is in self.config.name

        # dl_manager is a datasets.download.DownloadManager that can be used to download and extract URLS
        # It can accept any type or nested list/dict and will give back the same structure with the url replaced with path to local files.
        # By default the archives will be extracted and a path to a cached folder where they are extracted is returned instead of the archive
        urls = _URLS[self.config.name]
        data_file = dl_manager.download_and_extract(urls)
        return [
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                # These kwargs will be passed to _generate_examples
                gen_kwargs={
                    "filepath": data_file,
                    "split": "test"
                },
            ),
        ]

    # method parameters are unpacked from `gen_kwargs` as given in `_split_generators`
    def _generate_examples(self, filepath, split):
        # TODO: This method handles input defined in _split_generators to yield (key, example) tuples from the dataset.
        # The `key` is for legacy reasons (tfds) and is not important in itself, but must be unique for each example.
        with open(filepath, "r") as f:
            all_items = json.load(f)


        for idx, data in enumerate(all_items):
            yield idx, {
                        "text": data["text"],
                        "domain": data["domain"],
                        "name": data["name"],
                        "model": data["model"],
                        "kind": data["kind"],
            }

