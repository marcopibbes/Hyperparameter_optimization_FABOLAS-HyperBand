from hpo import HPO
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import math

class HyperbandHPO(HPO):
    def __init__(
        self,
        domains,
        R, 
        eta = 3,
        resource_type = 'epochs',
        metric_to_monitor = "loss",
        monitor_mode = min, 
        dataset_name = 'mnist',
        time_unit = 1,
        n_runs = 1
        ):
        assert monitor_mode in [min, max], "monitor_mode must be either 'min' or 'max'"
        super().__init__(
            resource_type = resource_type,
            domains = domains,
            metric_to_monitor = metric_to_monitor,
            monitor_mode = monitor_mode,
            dataset_name = dataset_name,
            time_unit = time_unit,
            n_runs = n_runs
        )

        self.eta = eta
        self.R = R
        self.private_hist = []

    def _run_optimization(self):
        R = self.R
        eta = self.eta

        s_max = int(math.log(R, eta))
        B = (s_max + 1) * R
        
        print(f"[INFO] - total budget = {B * (s_max + 1)}") #B is the bracket budget
        
        #precompute eta's powers
        eta_to_i = [1]
        for i in range(1, s_max + 1):
            eta_to_i.append(eta_to_i[-1]*eta)

        for s in range(s_max, -1 ,-1):
            n = math.ceil((B / R) * (eta_to_i[s] / (s + 1))) 
            r = R / eta_to_i[s]
            
            configs = self._get_random_configs(n)
            models = [self.build_model(config) for config in configs]

            self.private_hist.append({})
            for config in configs:
                key = str(config)
                self.private_hist[-1][key] = []
                
            resources_last_round = 0

            for i in range(s + 1):
                if not configs:
                    break
                
                n_i = n // eta_to_i[i]
                r_i = r * eta_to_i[i]
                remaining_resources = r_i - resources_last_round
                
                results = []
                for j, model in enumerate(models):
                    key = str(configs[j])
                    train_history = self._training_pipeline(model, configs[j], resources = int(remaining_resources)) 
                    test_result = self._evaluate_model(model)

                    self.private_hist[-1][key].extend(train_history[self.metric_to_monitor])
                    
                    results.append(test_result)
                    
                resources_last_round = r_i

                top_n = n_i // eta #max(n_i // eta, 1)

                metrics = [result[self.metric_to_monitor] for result in results]

                zipped_results = sorted(
                    zip(metrics, configs, models), 
                    key = lambda x: x[0], 
                    reverse = self.monitor_mode == max
                )
                
                top_results = zipped_results[:top_n]
                
                metrics, configs, models = zip(*top_results) if top_results else ([], [], [])
                metrics, configs, models = list(metrics), list(configs), list(models)  
            self.plot_bracket()

        return self.history



    def plot_bracket(self, bracket_idx=None, save_path="hyperband_brackets"):
        if not self.private_hist:
            print("No bracket history found. Run optimization first.")
            return
        
        # Create save directory if it doesn't exist
        os.makedirs(save_path, exist_ok=True)
        
        # Use the last bracket if not specified
        if bracket_idx is None:
            bracket_idx = len(self.private_hist) - 1
        
        if bracket_idx >= len(self.private_hist):
            print(f"Bracket index {bracket_idx} not found. Available brackets: 0-{len(self.private_hist)-1}")
            return
        
        bracket_data = self.private_hist[bracket_idx]
        
        # Set up the plot style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        fig.suptitle(f'Hyperband Bracket {bracket_idx + 1} - Training Curves', 
                    fontsize=16, fontweight='bold')
        
        # Extract data for plotting
        config_names = list(bracket_data.keys())
        n_configs = len(config_names)
        
        # Create a color map for different configurations
        colors = sns.color_palette("husl", n_configs)
        
        # Plot training curves
        for i, (config_name, history) in enumerate(bracket_data.items()):
            if history:  # Only plot if there's data
                epochs = range(1, len(history) + 1)
                ax.plot(epochs, history, 
                        color=colors[i], 
                        linewidth=2.5, 
                        alpha=0.8,
                        label=f'Config {i+1}',
                        marker='o',
                        markersize=4)
                
                # Mark the final point with a larger marker
                if len(history) > 0:
                    final_value = history[-1]
                    ax.scatter(len(history), final_value, 
                            color=colors[i], 
                            s=100, 
                            edgecolor='white', 
                            linewidth=2,
                            zorder=5)
                    
                    # Add annotation for final value
                    ax.annotate(f'{final_value:.3f}', 
                            (len(history), final_value),
                            xytext=(5, 5), 
                            textcoords='offset points',
                            fontsize=9,
                            fontweight='bold')
        
        # Customize the plot
        ax.set_xlabel('Training Epochs', fontsize=12)
        ax.set_ylabel(f'{self.metric_to_monitor.capitalize()}', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        # Save the plot
        filename = f'hyperband_bracket_{bracket_idx + 1}.png'
        filepath = os.path.join(save_path, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Bracket plot saved to: {filepath}")
        
        plt.show()