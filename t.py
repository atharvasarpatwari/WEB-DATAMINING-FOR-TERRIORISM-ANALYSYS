import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('ggplot')
sns.set_palette("husl")

class TerrorismNetworkAnalyzer:
    def __init__(self):
        self.networks = {}
        self.combined_network = nx.Graph()
        
    def load_data(self, data_config):
        """Load node and relation data from CSV files based on data_config"""
        print("Loading data...")
        
        for name, config in data_config.items():
            try:
                # Load nodes
                nodes_df = pd.read_csv(config['nodes'])
                nodes_df['Dataset'] = name
                self.networks[name] = {'nodes': nodes_df}
                print(f"Loaded {len(nodes_df)} nodes from {name}")
                
                # Load relations if available
                if config['relations'] is not None:
                    try:
                        relations_df = pd.read_csv(config['relations'])
                        self.networks[name]['relations'] = relations_df
                        print(f"Loaded {len(relations_df)} relations from {name}")
                    except Exception as e:
                        print(f"Error loading relations for {name}: {str(e)}")
                        self.networks[name]['relations'] = None
                else:
                    self.networks[name]['relations'] = None
                    print(f"No relations file for {name}")
                    
            except Exception as e:
                print(f"Error loading {name}: {str(e)}")
    
    def preprocess_data(self):
        """Clean and preprocess the data"""
        print("Preprocessing data...")
        
        for name, data in self.networks.items():
            nodes_df = data['nodes']
            
            # Clean date columns - handle different date column names
            date_columns = ['Arrest_Date', 'Release_Date', 'Death_Date', 'Date']
            for col in date_columns:
                if col in nodes_df.columns:
                    nodes_df[col] = pd.to_datetime(nodes_df[col], errors='coerce')
            
            # Fill missing values
            for col in ['Color', 'Group', 'Role']:
                if col in nodes_df.columns:
                    nodes_df[col] = nodes_df[col].fillna('Unknown')
            
            # Store processed data
            self.networks[name]['nodes'] = nodes_df
            
            # Build network graph (even if no relations exist)
            self._build_network(name)
    
    def _build_network(self, name):
        """Build a network graph from nodes and relations (if available)"""
        nodes_df = self.networks[name]['nodes']
        relations_df = self.networks[name]['relations']
        
        G = nx.Graph()
        
        # Add nodes
        for _, row in nodes_df.iterrows():
            # Handle different ID column names
            node_id = row.get('ID', row.get('Id', row.get('id', row.name)))
            attributes = {
                'group': row.get('Group', row.get('group', 'Unknown')),
                'color': row.get('Color', row.get('color', 'Unknown')),
                'role': row.get('Role', row.get('role', 'Unknown')),
                'arrest_date': row.get('Arrest_Date', row.get('Date', None)),
                'death_date': row.get('Death_Date', None),
                'dataset': name
            }
            G.add_node(node_id, **attributes)
        
        # Add edges if relations exist
        if relations_df is not None and not relations_df.empty:
            # Handle different column names for relations
            id_col = None
            tie_id_col = None
            
            for col in ['ID', 'Id', 'id', 'Source']:
                if col in relations_df.columns:
                    id_col = col
                    break
                    
            for col in ['Tie_ID', 'Tie_Id', 'tie_id', 'Target']:
                if col in relations_df.columns:
                    tie_id_col = col
                    break
            
            if id_col and tie_id_col:
                for _, row in relations_df.iterrows():
                    source = row[id_col]
                    target = row[tie_id_col]
                    
                    if source in G and target in G:
                        attributes = {
                            'tie_year': row.get('Tie_Year', row.get('Year', 'Unknown')),
                            'kinship': row.get('Kinship', 0),
                            'tie_extinguish': row.get('Tie_Extinguish', 'Unknown')
                        }
                        G.add_edge(source, target, **attributes)
        
        self.networks[name]['graph'] = G
        
        # Add to combined network
        self.combined_network = nx.compose(self.combined_network, G)
    
    def analyze_networks(self):
        """Perform analysis on all networks"""
        print("Analyzing networks...")
        
        results = {}
        for name, data in self.networks.items():
            if 'graph' in data:
                G = data['graph']
                results[name] = self._analyze_single_network(G, name)
        
        # Analyze combined network
        if len(self.combined_network.nodes()) > 0:
            results['combined'] = self._analyze_single_network(self.combined_network, 'Combined')
        
        return results
    
    def _analyze_single_network(self, G, name):
        """Analyze a single network graph"""
        analysis = {
            'name': name,
            'node_count': G.number_of_nodes(),
            'edge_count': G.number_of_edges(),
            'density': nx.density(G) if G.number_of_nodes() > 0 else 0,
            'connected_components': nx.number_connected_components(G),
            'avg_clustering': nx.average_clustering(G) if G.number_of_nodes() > 0 else 0,
        }
        
        # Degree analysis
        degrees = [d for n, d in G.degree()]
        analysis['avg_degree'] = np.mean(degrees) if degrees else 0
        analysis['max_degree'] = max(degrees) if degrees else 0
        
        # Centrality measures
        if G.number_of_nodes() > 0:
            try:
                betweenness = nx.betweenness_centrality(G)
                analysis['max_betweenness'] = max(betweenness.values()) if betweenness else 0
                analysis['avg_betweenness'] = np.mean(list(betweenness.values())) if betweenness else 0
                
                closeness = nx.closeness_centrality(G)
                analysis['max_closeness'] = max(closeness.values()) if closeness else 0
                analysis['avg_closeness'] = np.mean(list(closeness.values())) if closeness else 0
                
                # Eigenvector centrality
                try:
                    eigenvector = nx.eigenvector_centrality(G, max_iter=1000)
                    analysis['max_eigenvector'] = max(eigenvector.values()) if eigenvector else 0
                    analysis['avg_eigenvector'] = np.mean(list(eigenvector.values())) if eigenvector else 0
                except:
                    analysis['max_eigenvector'] = 0
                    analysis['avg_eigenvector'] = 0
            except:
                # Handle disconnected graphs
                analysis['max_betweenness'] = 0
                analysis['avg_betweenness'] = 0
                analysis['max_closeness'] = 0
                analysis['avg_closeness'] = 0
                analysis['max_eigenvector'] = 0
                analysis['avg_eigenvector'] = 0
        
        return analysis
    
    def identify_key_players(self, top_n=10):
        """Identify key players in each network based on centrality"""
        key_players = {}
        
        for name, data in self.networks.items():
            if 'graph' in data:
                G = data['graph']
                
                # Skip networks with no edges
                if G.number_of_edges() == 0:
                    continue
                
                # Calculate centrality measures
                try:
                    degree_centrality = nx.degree_centrality(G)
                    betweenness_centrality = nx.betweenness_centrality(G)
                    closeness_centrality = nx.closeness_centrality(G)
                    
                    # Get top players for each measure
                    top_degree = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]
                    top_betweenness = sorted(betweenness_centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]
                    top_closeness = sorted(closeness_centrality.items(), key=lambda x: x[1], reverse=True)[:top_n]
                    
                    key_players[name] = {
                        'degree_centrality': top_degree,
                        'betweenness_centrality': top_betweenness,
                        'closeness_centrality': top_closeness
                    }
                except:
                    print(f"Could not calculate centrality for {name} (might be disconnected)")
        
        return key_players
    
    def visualize_network(self, name, figsize=(12, 10)):
        """Visualize a specific network"""
        if name not in self.networks or 'graph' not in self.networks[name]:
            print(f"No graph data available for {name}")
            return
        
        G = self.networks[name]['graph']
        
        plt.figure(figsize=figsize)
        
        # Get node colors if available
        node_colors = []
        for node in G.nodes():
            color = G.nodes[node].get('color', 'blue')
            # Map color names to actual colors
            color_map = {'Red': 'red', 'Blue': 'blue', 'Unknown': 'gray', 'Green': 'green', 'Yellow': 'yellow'}
            node_colors.append(color_map.get(color, 'green'))
        
        # Layout the graph
        try:
            pos = nx.spring_layout(G, k=1, iterations=50)
        except:
            # If spring_layout fails, use circular layout
            pos = nx.circular_layout(G)
        
        # Draw the graph
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=200)
        
        # Draw edges only if they exist
        if G.number_of_edges() > 0:
            nx.draw_networkx_edges(G, pos, alpha=0.5)
        
        # Add labels to important nodes (those with high degree)
        degrees = dict(G.degree())
        if degrees and len(degrees) > 0:  # Check if degrees is not empty
            mean_degree = np.mean(list(degrees.values())) if degrees else 0
            important_nodes = [n for n in G.nodes() if degrees[n] > mean_degree]
            labels = {n: n for n in important_nodes}
            nx.draw_networkx_labels(G, pos, labels, font_size=8)
        
        plt.title(f"Terrorism Network: {name}")
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    def temporal_analysis(self):
        """Analyze temporal patterns in the data"""
        temporal_data = {}
        
        for name, data in self.networks.items():
            nodes_df = data['nodes']
            
            # Check for different date column names
            date_col = None
            for col in ['Arrest_Date', 'Date', 'date']:
                if col in nodes_df.columns:
                    date_col = col
                    break
            
            if date_col:
                arrest_dates = nodes_df[date_col].dropna()
                if not arrest_dates.empty:
                    # Convert to datetime if not already
                    if not pd.api.types.is_datetime64_any_dtype(arrest_dates):
                        arrest_dates = pd.to_datetime(arrest_dates, errors='coerce')
                    
                    arrest_dates = arrest_dates.dropna()
                    if not arrest_dates.empty:
                        arrest_years = arrest_dates.dt.year.value_counts().sort_index()
                        temporal_data[name] = {
                            'arrest_years': arrest_years,
                            'earliest_arrest': arrest_dates.min(),
                            'latest_arrest': arrest_dates.max()
                        }
        
        return temporal_data
    
    def generate_report(self):
        """Generate a comprehensive report of the analysis"""
        print("Generating analysis report...")
        
        # Analyze networks
        analysis_results = self.analyze_networks()
        
        # Identify key players
        key_players = self.identify_key_players()
        
        # Temporal analysis
        temporal_data = self.temporal_analysis()
        
        # Node attribute analysis
        node_attributes = self.analyze_node_attributes()
        
        # Create report
        report = {
            'network_analysis': analysis_results,
            'key_players': key_players,
            'temporal_analysis': temporal_data,
            'node_attributes': node_attributes
        }
        
        return report
    
    def plot_analysis_summary(self):
        """Create visualizations summarizing the analysis"""
        analysis_results = self.analyze_networks()
        
        # Prepare data for plotting
        networks = []
        node_counts = []
        edge_counts = []
        densities = []
        components = []
        avg_degrees = []
        
        for name, data in analysis_results.items():
            networks.append(name)
            node_counts.append(data['node_count'])
            edge_counts.append(data['edge_count'])
            densities.append(data['density'])
            components.append(data['connected_components'])
            avg_degrees.append(data['avg_degree'])
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Node count bar plot
        bars = axes[0, 0].bar(networks, node_counts, color='skyblue')
        axes[0, 0].set_title('Number of Nodes by Network')
        axes[0, 0].tick_params(axis='x', rotation=45)
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Edge count bar plot
        bars = axes[0, 1].bar(networks, edge_counts, color='lightcoral')
        axes[0, 1].set_title('Number of Edges by Network')
        axes[0, 1].tick_params(axis='x', rotation=45)
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Density bar plot
        bars = axes[0, 2].bar(networks, densities, color='lightgreen')
        axes[0, 2].set_title('Network Density by Network')
        axes[0, 2].tick_params(axis='x', rotation=45)
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[0, 2].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom')
        
        # Connected components bar plot
        bars = axes[1, 0].bar(networks, components, color='gold')
        axes[1, 0].set_title('Number of Connected Components by Network')
        axes[1, 0].tick_params(axis='x', rotation=45)
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Average degree bar plot
        bars = axes[1, 1].bar(networks, avg_degrees, color='orange')
        axes[1, 1].set_title('Average Degree by Network')
        axes[1, 1].tick_params(axis='x', rotation=45)
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom')
                    
        # Remove empty subplot
        fig.delaxes(axes[1, 2])
        
        plt.tight_layout()
        plt.show()
        
        # Temporal analysis plot if data available
        temporal_data = self.temporal_analysis()
        if temporal_data:
            plt.figure(figsize=(12, 6))
            for name, data in temporal_data.items():
                if 'arrest_years' in data:
                    plt.plot(data['arrest_years'].index, data['arrest_years'].values, 
                            marker='o', label=name)
            
            plt.title('Arrests Over Time')
            plt.xlabel('Year')
            plt.ylabel('Number of Arrests')
            plt.legend()
            plt.grid(True)
            plt.show()
            
    def analyze_node_attributes(self):
        """Analyze node attributes across all networks"""
        attribute_analysis = {}
        
        for name, data in self.networks.items():
            nodes_df = data['nodes']
            attribute_analysis[name] = {}
            
            # Analyze Group attribute
            if 'Group' in nodes_df.columns:
                group_counts = nodes_df['Group'].value_counts()
                attribute_analysis[name]['Group'] = {
                    'counts': group_counts.to_dict(),
                    'top': group_counts.index[0] if not group_counts.empty else 'None'
                }
            
            # Analyze Role attribute
            if 'Role' in nodes_df.columns:
                role_counts = nodes_df['Role'].value_counts()
                attribute_analysis[name]['Role'] = {
                    'counts': role_counts.to_dict(),
                    'top': role_counts.index[0] if not role_counts.empty else 'None'
                }
            
            # Analyze Color attribute
            if 'Color' in nodes_df.columns:
                color_counts = nodes_df['Color'].value_counts()
                attribute_analysis[name]['Color'] = {
                    'counts': color_counts.to_dict(),
                    'top': color_counts.index[0] if not color_counts.empty else 'None'
                }
        
        return attribute_analysis
    
    def plot_node_attribute_distribution(self, attribute='Group', top_n=10, figsize=(12, 8)):
        """Plot distribution of node attributes across networks"""
        plt.figure(figsize=figsize)
        
        # Collect data for the specified attribute
        attribute_data = {}
        for name, data in self.networks.items():
            nodes_df = data['nodes']
            if attribute in nodes_df.columns:
                counts = nodes_df[attribute].value_counts()
                # Get top_n categories
                top_counts = counts.head(top_n)
                attribute_data[name] = top_counts
        
        # Create a DataFrame for easier plotting
        if attribute_data:
            # Get all unique categories
            all_categories = set()
            for counts in attribute_data.values():
                all_categories.update(counts.index)
            
            # Create a DataFrame with network as index and categories as columns
            df = pd.DataFrame(index=attribute_data.keys(), columns=list(all_categories))
            for name, counts in attribute_data.items():
                for category, count in counts.items():
                    df.loc[name, category] = count
            
            df = df.fillna(0)
            
            # Plot stacked bar chart
            ax = df.plot(kind='bar', stacked=True, figsize=figsize)
            plt.title(f'Distribution of {attribute} Across Networks')
            plt.xlabel('Network')
            plt.ylabel('Count')
            plt.xticks(rotation=45)
            plt.legend(title=attribute, bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            plt.show()
        else:
            print(f"Attribute '{attribute}' not found in any network.")
            
    def plot_degree_distribution(self, network_name, figsize=(10, 6)):
        """Plot degree distribution for a specific network"""
        if network_name not in self.networks or 'graph' not in self.networks[network_name]:
            print(f"No graph data available for {network_name}")
            return
        
        G = self.networks[network_name]['graph']
        
        if G.number_of_nodes() == 0:
            print(f"No nodes in network {network_name}")
            return
            
        # Get degree distribution
        degrees = [d for n, d in G.degree()]
        degree_counts = Counter(degrees)
        x, y = zip(*degree_counts.items())
        
        plt.figure(figsize=figsize)
        plt.bar(x, y, color='teal')
        plt.title(f'Degree Distribution for {network_name}')
        plt.xlabel('Degree')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        plt.show()
        
    def plot_centrality_comparison(self, network_name, figsize=(12, 8)):
        """Compare different centrality measures for a network"""
        if network_name not in self.networks or 'graph' not in self.networks[network_name]:
            print(f"No graph data available for {network_name}")
            return
        
        G = self.networks[network_name]['graph']
        
        if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
            print(f"Not enough data for centrality analysis in {network_name}")
            return
            
        # Calculate centrality measures
        try:
            degree_centrality = nx.degree_centrality(G)
            betweenness_centrality = nx.betweenness_centrality(G)
            closeness_centrality = nx.closeness_centrality(G)
            
            # Get top 10 nodes for each measure
            top_degree = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
            top_betweenness = sorted(betweenness_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
            top_closeness = sorted(closeness_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
            
            # Extract node IDs and values
            degree_nodes, degree_values = zip(*top_degree)
            betweenness_nodes, betweenness_values = zip(*top_betweenness)
            closeness_nodes, closeness_values = zip(*top_closeness)
            
            # Create subplots
            fig, axes = plt.subplots(3, 1, figsize=figsize)
            
            # Plot degree centrality
            axes[0].bar(degree_nodes, degree_values, color='skyblue')
            axes[0].set_title('Top 10 Nodes by Degree Centrality')
            axes[0].tick_params(axis='x', rotation=45)
            
            # Plot betweenness centrality
            axes[1].bar(betweenness_nodes, betweenness_values, color='lightcoral')
            axes[1].set_title('Top 10 Nodes by Betweenness Centrality')
            axes[1].tick_params(axis='x', rotation=45)
            
            # Plot closeness centrality
            axes[2].bar(closeness_nodes, closeness_values, color='lightgreen')
            axes[2].set_title('Top 10 Nodes by Closeness Centrality')
            axes[2].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Error calculating centrality measures: {e}")

# Example usage
if __name__ == "__main__":
    # Define data configuration
    data_config = {
        'AE': {
            'nodes': 'AE_Nodes_Public_Version2.csv',
            'relations': 'AE_Relations_Public_Version2.csv'
        },
        'Bali2002': {
            'nodes': 'Bali1_Nodes_Public_Version2.csv',
            'relations': 'Bali1_Relations_Public_Version2.csv'
        },
        'Bali2005': {
            'nodes': 'Bali2_Nodes_Public_Version2.csv',
            'relations': 'Bali2_Relations_Public_Version2.csv'
        },
        'CE': {
            'nodes': 'CE_Nodes_Public_Version2.csv',
            'relations': 'CE_Relations_Public_Version2.csv'
        },
        'HAM911': {
            'nodes': 'Hamburg_Nodes_Public_Version2.csv',
            'relations': 'Hamburg_Relations_Public_Version2.csv'
        },
        'MAD': {
            'nodes': 'Madrid_Nodes_Public_Version2.csv',
            'relations': 'Madrid_Relations_Public_Version2.csv'
        },
        'PAR': {
            'nodes': 'PAR_Nodes_Public_Version2.csv',
            'relations': None
        },
        'SEA': {
            'nodes': 'SEA_Nodes_Public_Version2.csv',
            'relations': None
        },
        'VIV': {
            'nodes': 'Vivace_Nodes_Public_Version2.csv',
            'relations': 'Vivace_Relations_Public_Version2.csv'
        }
    }
    
    # Initialize analyzer
    analyzer = TerrorismNetworkAnalyzer()
    
    # Load data
    analyzer.load_data(data_config)
    
    # Preprocess data
    analyzer.preprocess_data()
    
    # Generate and print report
    report = analyzer.generate_report()
    
    # Print network analysis results
    print("\n=== NETWORK ANALYSIS RESULTS ===")
    for network, data in report['network_analysis'].items():
        print(f"\n{network}:")
        for key, value in data.items():
            print(f"  {key}: {value}")
    
    # Print key players
    print("\n=== KEY PLAYERS ===")
    for network, data in report['key_players'].items():
        print(f"\n{network} - Top by Degree Centrality:")
        for node, score in data['degree_centrality']:
            print(f"  Node {node}: {score:.4f}")
    
    # Print node attribute analysis
    print("\n=== NODE ATTRIBUTE ANALYSIS ===")
    for network, data in report['node_attributes'].items():
        print(f"\n{network}:")
        for attr, attr_data in data.items():
            print(f"  {attr}: Top category = {attr_data['top']}")
    
    # Create visualizations
    analyzer.plot_analysis_summary()
    
    # Plot node attribute distributions
    analyzer.plot_node_attribute_distribution(attribute='Group')
    analyzer.plot_node_attribute_distribution(attribute='Role')
    analyzer.plot_node_attribute_distribution(attribute='Color')
    
    # Plot degree distributions for each network
    for network in data_config.keys():
        analyzer.plot_degree_distribution(network)
    
    # Plot centrality comparisons for networks with edges
    for network in data_config.keys():
        if network in ['PAR', 'SEA']:  # These networks have no relations
            continue
        analyzer.plot_centrality_comparison(network)
    
    # Visualize specific networks
    for network in data_config.keys():
        analyzer.visualize_network(network)