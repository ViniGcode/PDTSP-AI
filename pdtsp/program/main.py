import math
import random
import sys
import os

BKS_VALUES = {
    "pdtsp-n105": 6019,
    "pdtsp-n171": 10203,
    "pdtsp-n213": 7314,
    "pdtsp-n289": 14447,
    "pdtsp-n317": 9901,
    "pdtsp-n335": 16002,
    "pdtsp-n401": 13399,
    "pdtsp-n459": 12350,
    "pdtsp-n547": 20126,
    "pdtsp-n599": 21017
}

class Location:
    def __init__(self, id, x, y, type_val=None, pair_val=None):
        self.id = int(id)
        self.x = float(x)
        self.y = float(y)
        self.type = int(type_val) if type_val is not None else -1
        self.pair = int(pair_val) if pair_val is not None else -1

def parse_instance(file_path):
    locations = {}
    pickup_pairs = {}

    with open(file_path, 'r') as f:
        total_nodes_in_file = int(f.readline().strip()) 

        depot_line = f.readline().strip().split()
        depot_id = int(depot_line[0])
        depot_x = float(depot_line[1])
        depot_y = float(depot_line[2])
        locations[depot_id] = Location(id=depot_id, x=depot_x, y=depot_y)

        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            
            loc_id = int(parts[0])
            loc_x = float(parts[1])
            loc_y = float(parts[2])
            loc_type = int(parts[3])
            loc_pair = int(parts[4])
            
            loc_obj = Location(id=loc_id, x=loc_x, y=loc_y, type_val=loc_type, pair_val=loc_pair)
            locations[loc_id] = loc_obj
            
            if loc_obj.type == 1:
                pickup_pairs[loc_id] = loc_obj.pair
        
    num_requests = (total_nodes_in_file - 1) // 2 

    return num_requests, locations, pickup_pairs

def calculate_distance(loc1, loc2):
    return math.sqrt((loc1.x - loc2.x)**2 + (loc1.y - loc2.y)**2)

def decode_solution(chromosome, locations, pickup_pairs):
    
    sequencing_list_raw = []
    chromosome_index = 0
    
    non_depot_ids = sorted([loc_id for loc_id in locations if locations[loc_id].type != -1])

    for loc_id in non_depot_ids: 
        if chromosome_index < len(chromosome):
            sequencing_list_raw.append((chromosome[chromosome_index], loc_id))
            chromosome_index += 1
        else:
            print(f"Aviso: Cromossomo menor que o esperado. ID {loc_id} não adicionado à sequência.")
    
    sequencing_list_raw.sort(key=lambda item: item[0])
    
    permutation = [item[1] for item in sequencing_list_raw]
    
    final_tour = [1]
    visited_pickups = set()
    pending_deliveries = set()

    for loc_id in permutation:
        current_loc = locations[loc_id]
        
        if current_loc.type == 0:
            final_tour.append(loc_id)
            visited_pickups.add(loc_id)
            
            delivery_id = current_loc.pair
            if delivery_id in pending_deliveries:
                final_tour.append(delivery_id)
                pending_deliveries.remove(delivery_id)
                
        elif current_loc.type == 1:
            pickup_id_for_this_delivery = current_loc.pair
            
            if pickup_id_for_this_delivery in visited_pickups:
                final_tour.append(loc_id)
            else:
                pending_deliveries.add(loc_id)
    
    for loc_id in sorted(list(pending_deliveries)): 
        final_tour.append(loc_id)
        
    final_tour.append(1)

    total_distance = 0.0
    for i in range(len(final_tour) - 1):
        loc_a = locations[final_tour[i]]
        loc_b = locations[final_tour[i+1]]
        total_distance += calculate_distance(loc_a, loc_b)
        
    return total_distance, final_tour

class BiasedRandomKeyGeneticAlgorithm:
    def __init__(self, num_requests, locations, pickup_pairs, config):
        self.num_requests = num_requests
        self.locations = locations
        self.pickup_pairs = pickup_pairs
        
        self.population_size = config['population_size']
        self.elite_fraction = config['elite_fraction']
        self.mutant_fraction = config['mutant_fraction']
        self.rho_e = config['rho_e']
        self.max_generations = config['max_generations']
        
        self.elite_size = int(self.population_size * self.elite_fraction)
        self.mutant_size = int(self.population_size * self.mutant_fraction)
        self.crossover_offspring_size = self.population_size - self.elite_size - self.mutant_size
        
        self.chromosome_size = 2 * self.num_requests
        self.population = []

    def _generate_random_chromosome(self):
        chromosome = []
        for _ in range(self.chromosome_size):
            chromosome.append(random.random())
        return chromosome

    def _crossover(self, elite_parent, non_elite_parent):
        offspring = []
        for i in range(self.chromosome_size):
            if random.random() < self.rho_e:
                offspring.append(elite_parent[i])
            else:
                offspring.append(non_elite_parent[i])
        return offspring

    def run(self):
        for _ in range(self.population_size):
            self.population.append(self._generate_random_chromosome())
            
        best_solution_so_far = {'cost': float('inf'), 'tour': []}

        for gen in range(self.max_generations):
            population_with_fitness = []
            for chromosome in self.population:
                cost, tour = decode_solution(chromosome, self.locations, self.pickup_pairs)
                population_with_fitness.append({'chromosome': chromosome, 'cost': cost, 'tour': tour})
            
            population_with_fitness.sort(key=lambda x: x['cost'])
            
            if population_with_fitness[0]['cost'] < best_solution_so_far['cost']:
                best_solution_so_far = population_with_fitness[0]

            next_population = []
            
            elite_chromosomes = [item['chromosome'] for item in population_with_fitness[:self.elite_size]]
            next_population.extend(elite_chromosomes)
            
            mutant_chromosomes = [self._generate_random_chromosome() for _ in range(self.mutant_size)]
            next_population.extend(mutant_chromosomes)
            
            non_elite_chromosomes = [item['chromosome'] for item in population_with_fitness[self.elite_size:]]
            for _ in range(self.crossover_offspring_size):
                elite_parent = random.choice(elite_chromosomes)
                non_elite_parent = random.choice(non_elite_chromosomes)
                offspring = self._crossover(elite_parent, non_elite_parent)
                next_population.append(offspring)
            
            self.population = next_population
        
        return best_solution_so_far


class SimulatedAnnealingAlgorithm:
    def __init__(self, num_requests, locations, pickup_pairs, config):
        self.num_requests = num_requests
        self.locations = locations
        self.pickup_pairs = pickup_pairs
        
        self.initial_temp = config.get('initial_temp', 1000)
        self.cooling_rate = config.get('cooling_rate', 0.995)
        self.min_temp = config.get('min_temp', 0.01)
        self.max_iterations = config.get('max_iterations', 50000)

        self.non_depot_node_ids = sorted([loc_id for loc_id in locations if locations[loc_id].type != -1])
        
    def _calculate_tour_cost(self, tour_ids):
        total = 0
        for i in range(len(tour_ids) - 1):
            loc_a = self.locations[tour_ids[i]]
            loc_b = self.locations[tour_ids[i + 1]]
            total += calculate_distance(loc_a, loc_b)
        return total

    def _generate_neighbor(self, current_tour_ids):
        new_tour_ids = current_tour_ids[:]
        
        while True:
            i, j = random.sample(range(len(new_tour_ids)), 2)
            
            id_i = new_tour_ids[i]
            id_j = new_tour_ids[j]

            p_i = self.locations[id_i]
            p_j = self.locations[id_j]

            is_delivery_i_paired_with_j = (p_i.type == 1 and p_i.pair == id_j)
            is_delivery_j_paired_with_i = (p_j.type == 1 and p_j.pair == id_i)

            if is_delivery_i_paired_with_j or is_delivery_j_paired_with_i:
                continue
            
            new_tour_ids[i], new_tour_ids[j] = new_tour_ids[j], new_tour_ids[i]
            break
        
        return new_tour_ids

    def run(self):
        initial_chromosome_for_sa = [random.random() for _ in range(2 * self.num_requests)]
        
        initial_cost, initial_tour_sequence = decode_solution(initial_chromosome_for_sa, self.locations, self.pickup_pairs)

        current_solution = {'cost': initial_cost, 'tour': initial_tour_sequence}
        best_solution = current_solution

        temp = self.initial_temp

        for iteration in range(self.max_iterations):
            if temp < self.min_temp:
                break

            current_inner_tour = current_solution['tour'][1:-1] 
            
            if len(current_inner_tour) < 2:
                new_tour = current_solution['tour']
            else:
                neighbor_inner_tour = self._generate_neighbor(current_inner_tour)
                new_tour = [1] + neighbor_inner_tour + [1]
            
            new_cost = self._calculate_tour_cost(new_tour)

            delta = new_cost - current_solution['cost']
            
            if delta < 0 or random.random() < math.exp(-delta / temp):
                current_solution = {'cost': new_cost, 'tour': new_tour}
                
                if current_solution['cost'] < best_solution['cost']:
                    best_solution = current_solution

            temp *= self.cooling_rate

        return best_solution

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python seu_programa.py <nome_da_instancia>")
        print("Exemplo: python seu_programa.py pdtsp-n105")
        sys.exit(1)

    instance_name = sys.argv[1]
    
    instance_folder = "instances" 
    instance_file_path = os.path.join(instance_folder, instance_name)

    brkga_config = {
        'population_size': 200,
        'elite_fraction': 0.20,
        'mutant_fraction': 0.15,
        'rho_e': 0.7,
        'max_generations': 300
    }

    sa_config = {
        'initial_temp': 1000.0,
        'cooling_rate': 0.995,
        'min_temp': 0.01,
        'max_iterations': 50000
    }

    print(f"Processando a instância: {instance_name} (Arquivo: {instance_file_path})")
    
    try:
        num_requests, locations_data, pairs_data = parse_instance(instance_file_path)
        
        if instance_name not in BKS_VALUES:
            print(f"Aviso: BKS para a instância '{instance_name}' não encontrado. GAP não será calculado.")
            bks_value = None
        else:
            bks_value = BKS_VALUES[instance_name]

    except FileNotFoundError:
        print(f"Erro: Arquivo da instância '{instance_file_path}' não encontrado.")
        sys.exit(1)
    except Exception as e:
        print(f"Erro ao ler a instância '{instance_file_path}': {e}")
        sys.exit(1)
    
    print("\n--- Executando BRKGA ---")
    brkga = BiasedRandomKeyGeneticAlgorithm(
        num_requests=num_requests,
        locations=locations_data,
        pickup_pairs=pairs_data,
        config=brkga_config
    )
    
    best_brkga_solution = brkga.run()
    
    print(f"BRKGA - Melhor Custo: {best_brkga_solution['cost']:.2f}")
    if bks_value is not None:
        if best_brkga_solution['cost'] != float('inf'):
            gap_brkga = ((best_brkga_solution['cost'] - bks_value) / bks_value) * 100
            print(f"BRKGA - GAP em relação ao BKS: {gap_brkga:.2f}%")
        else:
            print("BRKGA - Não foi possível encontrar uma solução válida (custo infinito).")
    
    print("\n--- Executando Simulated Annealing ---")
    sa_algorithm = SimulatedAnnealingAlgorithm(
        num_requests=num_requests,
        locations=locations_data,
        pickup_pairs=pairs_data,
        config=sa_config
    )
    
    best_sa_solution = sa_algorithm.run()

    print(f"Simulated Annealing - Melhor Custo: {best_sa_solution['cost']:.2f}")
    if bks_value is not None:
        if best_sa_solution['cost'] != float('inf'):
            gap_sa = ((best_sa_solution['cost'] - bks_value) / bks_value) * 100
            print(f"Simulated Annealing - GAP em relação ao BKS: {gap_sa:.2f}%")
        else:
            print("Simulated Annealing - Não foi possível encontrar uma solução válida (custo infinito).")

    print("\n--- Resumo Comparativo Final ---")
    print(f"Instância: {instance_name}")
    if bks_value is not None:
        print(f"BKS: {bks_value}")
    
    brkga_cost_str = f"{best_brkga_solution['cost']:.2f}" if best_brkga_solution['cost'] != float('inf') else "N/A"
    brkga_gap_str = f"{gap_brkga:.2f}%" if bks_value is not None and best_brkga_solution['cost'] != float('inf') else "N/A"
    print(f"BRKGA Custo: {brkga_cost_str} (GAP: {brkga_gap_str})")

    sa_cost_str = f"{best_sa_solution['cost']:.2f}" if best_sa_solution['cost'] != float('inf') else "N/A"
    sa_gap_str = f"{gap_sa:.2f}%" if bks_value is not None and best_sa_solution['cost'] != float('inf') else "N/A"
    print(f"SA Custo: {sa_cost_str} (GAP: {sa_gap_str})")
