import re

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class MyPPOTrainer:
    def __init__(
        self,
        model,
        tokenizer,
        reward_model,
        dataloader,
        ppo_config,
        analyzer,
        correlator,
        all_variable_set,
        system_name,
        log_dir="outputs/tensorboard",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.reward_model = reward_model
        self.dataloader = dataloader
        self.ppo_config = ppo_config
        self.device = getattr(
            model,
            "device",
            torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError(
                "The Correlator has no trainable parameters; load or create a trainable LoRA adapter."
            )
        self.optimizer = torch.optim.AdamW(trainable, lr=ppo_config.learning_rate)
        self.analyzer = analyzer
        self.correlator = correlator
        self.all_variable_set = all_variable_set
        self.system_name = system_name
        self.running_baseline = 0.0
        self.writer = SummaryWriter(log_dir=log_dir)

    @staticmethod
    def _extract_system_window(prompt):
        match = re.search(
            r"(<system=[^>]+>.*?)(?=<treatment>|$)", prompt, flags=re.DOTALL
        )
        return match.group(1).strip() if match else prompt.strip()

    def _build_correlator_prompt(self, sample):
        analyzer_input = {
            "prompt": self._extract_system_window(sample["text"]),
            "patient_id": sample["patient_id"],
            "system_name": sample["system_name"],
            "end_time": sample["t"],
        }
        summary = self.analyzer.summarize(analyzer_input)
        candidates = [
            f"{system}.{variable}"
            for system, variables in self.all_variable_set.items()
            if system != sample["system_name"]
            for variable in variables
        ]
        candidate_block = "<candidate>\n" + "\n".join(candidates) + "\n</candidate>"
        instruction = (
            f"Select only relevant non-{sample['system_name']} variables from the candidate block. "
            "Return one fully qualified variable per line and no variables outside the candidate block. "
            "If no external variable is useful, return an empty reference block. "
            "Return exactly one <reference> block and no text outside it."
        )
        return f"{sample['text']}\n{summary}\n{candidate_block}\n{instruction}"

    def generate_responses_batch(self, batch_samples):
        prompts = [self._build_correlator_prompt(sample) for sample in batch_samples]
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.ppo_config.max_sequence_length,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.ppo_config.max_new_tokens,
                do_sample=True,
            )
        prompt_length = inputs["input_ids"].shape[1]
        generated_ids = outputs[:, prompt_length:]
        pad_token_id = self.tokenizer.pad_token_id
        generated_mask = generated_ids.ne(pad_token_id).long()
        responses = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        parsed_actions = [
            self.correlator.parse_reference_action(
                response, sample["system_name"], self.all_variable_set
            )
            for response, sample in zip(responses, batch_samples)
        ]
        valid_refs_batch = [action["references"] for action in parsed_actions]
        action_valid_batch = [action["is_valid"] for action in parsed_actions]
        return (
            responses,
            valid_refs_batch,
            action_valid_batch,
            inputs["input_ids"],
            inputs["attention_mask"],
            generated_ids,
            generated_mask,
        )

    def compute_logprobs_and_entropy(
        self,
        prompt_ids,
        prompt_mask,
        response_ids,
        response_mask,
    ):
        prompt_ids = prompt_ids.to(self.device)
        prompt_mask = prompt_mask.to(self.device)
        inputs = torch.cat([prompt_ids, response_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, response_mask], dim=1)
        outputs = self.model(input_ids=inputs, attention_mask=attention_mask)
        prompt_length = prompt_ids.shape[1]
        response_length = response_ids.shape[1]
        logits = outputs.logits[
            :, prompt_length - 1:prompt_length + response_length - 1, :
        ]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        selected = log_probs.gather(-1, response_ids.unsqueeze(-1)).squeeze(-1)
        mask = response_mask.to(selected.dtype)
        sequence_logprobs = (selected * mask).sum(dim=1)
        probabilities = log_probs.exp()
        token_entropy = -(probabilities * log_probs).sum(dim=-1)
        entropy = (token_entropy * mask).sum() / mask.sum().clamp_min(1.0)
        return sequence_logprobs, entropy

    def _prepare_actions(
        self,
        batch,
        responses,
        valid_refs,
        action_valid,
        policy_input_ids,
        policy_attention_mask,
        response_ids,
        response_mask,
    ):
        return {
            "input_ids": policy_input_ids,
            "attention_mask": policy_attention_mask,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "gt": batch["gt"],
            "patient_id": batch["patient_id"],
            "system_name": batch["system_name"],
            "t": batch["t"],
            "samples": batch["samples"],
            "responses": responses,
            "valid_refs": valid_refs,
            "action_valid": action_valid,
        }

    def train(self, num_epochs=1):
        global_step = 0
        for epoch in range(num_epochs):
            self.analyzer.clear_history()
            for batch in tqdm(
                self.dataloader, desc=f"{self.system_name}: epoch {epoch + 1}"
            ):
                (
                    responses,
                    valid_refs,
                    action_valid,
                    policy_input_ids,
                    policy_attention_mask,
                    response_ids,
                    response_mask,
                ) = self.generate_responses_batch(batch["samples"])
                prepared = self._prepare_actions(
                    batch,
                    responses,
                    valid_refs,
                    action_valid,
                    policy_input_ids,
                    policy_attention_mask,
                    response_ids,
                    response_mask,
                )
                with torch.no_grad():
                    old_logprobs, _ = self.compute_logprobs_and_entropy(
                        prepared["input_ids"],
                        prepared["attention_mask"],
                        prepared["response_ids"],
                        prepared["response_mask"],
                    )
                references = []
                for sample, selected in zip(
                    prepared["samples"], prepared["valid_refs"]
                ):
                    time_tags = re.findall(r"<ICU Time=[^>]+>", sample["text"])
                    references.append(
                        self.correlator.build_reference_block_from_prompt(
                            valid_refs=selected,
                            patient_id=sample["patient_id"],
                            time_tag=time_tags[-1] if time_tags else None,
                            prompt_path=self.ppo_config.data_path,
                        )
                    )
                rewards = self.reward_model(
                    [sample["text"] for sample in prepared["samples"]],
                    references,
                    prepared["gt"],
                ).float().to(self.device)
                action_valid_tensor = torch.tensor(
                    prepared["action_valid"], dtype=torch.bool, device=self.device
                )
                rewards = torch.where(
                    action_valid_tensor,
                    rewards,
                    torch.full_like(rewards, self.ppo_config.invalid_action_reward),
                )
                action_counts = torch.tensor(
                    [len(selected) for selected in prepared["valid_refs"]],
                    dtype=torch.float32,
                    device=self.device,
                )
                shaped_rewards = (
                    rewards - self.ppo_config.sparsity_coefficient * action_counts
                )
                advantages = shaped_rewards - self.running_baseline

                for _ in range(self.ppo_config.ppo_epochs):
                    logprobs, entropy = self.compute_logprobs_and_entropy(
                        prepared["input_ids"],
                        prepared["attention_mask"],
                        prepared["response_ids"],
                        prepared["response_mask"],
                    )
                    log_ratio = (logprobs - old_logprobs).clamp(-20.0, 20.0)
                    ratio = log_ratio.exp()
                    unclipped = ratio * advantages
                    clipped = torch.clamp(
                        ratio,
                        1.0 - self.ppo_config.clip_range,
                        1.0 + self.ppo_config.clip_range,
                    ) * advantages
                    policy_loss = -torch.minimum(unclipped, clipped).mean()
                    loss = policy_loss - self.ppo_config.entropy_coefficient * entropy
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        self.ppo_config.max_grad_norm,
                    )
                    self.optimizer.step()

                reward_mean = rewards.mean().item()
                shaped_reward_mean = shaped_rewards.mean().item()
                self.running_baseline = (
                    self.ppo_config.baseline_alpha * shaped_reward_mean
                    + (1.0 - self.ppo_config.baseline_alpha) * self.running_baseline
                )
                self.writer.add_scalar("Loss/policy", policy_loss.item(), global_step)
                self.writer.add_scalar("Policy/entropy", entropy.item(), global_step)
                self.writer.add_scalar("Reward/mean", reward_mean, global_step)
                self.writer.add_scalar(
                    "Reward/shaped_mean", shaped_reward_mean, global_step
                )
                self.writer.add_scalar(
                    "Reference/invalid_rate",
                    1.0 - action_valid_tensor.float().mean().item(),
                    global_step,
                )
                self.writer.add_scalar(
                    "Reference/count_mean", action_counts.mean().item(), global_step
                )
                global_step += 1

        self.writer.close()
