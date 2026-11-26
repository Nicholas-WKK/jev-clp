"""Inference tokenizer and readout positions extracted from the v5.7 collator."""
import re
import torch

STATE_START = '<|fim_prefix|>'
QUESTION_START = '<|fim_middle|>'
OPTION_START = '<|box_start|>'
OPTION_END = '<|box_end|>'
DECIDE = '<|fim_suffix|>'
CONTROL_TOKEN = re.compile('<\\|([A-Za-z0-9_]+)\\|>')

def escape_control_tokens(text):
    return CONTROL_TOKEN.sub('<¦\\1¦>', text)

class TrainCollator:

    def __init__(self, processor, ephstorage_prefix, min_options=2, max_options=8):
        if not 2 <= min_options <= max_options <= 8:
            raise ValueError('Expected 2 <= min_options <= max_options <= 8')
        self.processor = processor
        self.ephstorage_prefix = ephstorage_prefix
        self.min_options = min_options
        self.max_options = max_options
        tokenizer = processor.tokenizer
        marker_ids = {marker: tokenizer.convert_tokens_to_ids(marker) for marker in (STATE_START, QUESTION_START, OPTION_START, OPTION_END, DECIDE)}
        if any((value is None or value == tokenizer.unk_token_id for value in marker_ids.values())):
            raise ValueError('State, question, candidate and decide markers must be tokenizer tokens')
        self.state_id = marker_ids[STATE_START]
        self.question_id = marker_ids[QUESTION_START]
        self.option_end_id = marker_ids[OPTION_END]
        self.decide_id = marker_ids[DECIDE]

    def _tokenize(self, messages, image_counts):
        output = self.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors='pt', processor_kwargs={'text_kwargs': {'padding': True, 'truncation': False}, 'images_kwargs': {}, 'audio_kwargs': {}, 'videos_kwargs': {}, 'common_kwargs': {'return_tensors': 'pt'}})
        if 'image_grid_thw' in output:
            output['num_images_per_sample'] = torch.tensor(image_counts)
        features = dict(output)
        attention = features.get('attention_mask', torch.ones_like(features['input_ids']))
        positions = []
        for (ids, mask) in zip(features['input_ids'], attention):
            state = torch.where((ids == self.state_id) & mask.bool())[0]
            question = torch.where((ids == self.question_id) & mask.bool())[0]
            ends = torch.where((ids == self.option_end_id) & mask.bool())[0]
            decide = torch.where((ids == self.decide_id) & mask.bool())[0]
            if len(state) != 1 or len(question) != 1 or (not self.min_options <= len(ends) <= self.max_options) or (len(decide) != 1) or (not (state[0] < question[0] < ends[0] and ends[-1] < decide[0])):
                raise ValueError('Expected state, question, candidate-end and decide markers in order')
            padding = ends[-1].repeat(self.max_options - len(ends))
            positions.append(torch.cat([ends, padding, decide]))
        features['readout_positions'] = torch.stack(positions)
        return features
