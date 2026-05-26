import dgl
import torch
from dgl.data import DGLDataset
from typing import List, Tuple, Sequence, Optional
from pymatgen.core import Structure
from pymatgen.analysis.local_env import CrystalNN
from pymatgen.analysis.graphs import StructureGraph
from torch.utils.data import Dataset
import numpy as np
import os
import time

def cifs_to_graphs(zeo_dir, si_only = False, coords_type = 'frac_coords', binned_coords = False, exclude_asymmetric = True, num_nodes_limit = 1401, meshgrid_nodes = False, return_graphs = True):
    '''
    Converts CIFs to appropriate tensor format.
    zeo_dir: directory containing CIFs.
    si_only: determines whether to include oxygens in the graph.
    coords_type: frac_coords or cart_coords.
    binned_coords: bins continuous coordinate values into discrete bins.
    exclude_asymmetric: excludes CIFs that produce asymmetric adjacency matrices. Not sure how or why asymmetric matrices occur, but they do.
    num_nodes_limit: will exclude CIF files whose unit cells exceed the given value.
    meshgrid_nodes: changes the src and dst tensors, which contain node pairs between which there exists an edge, to include all possible node pairs.
        Also changes edge features to essentially be a flattened version of the adjacency matrix: 1 if there is an edge, 0 otherwise.
    return_graphs: if True, returns DGL graphs. If False, returns tensors that reflect equivalent structures (e.g. node pairs.)
    '''
    graphs = []
    adj_matxs = []
    zeo_codes = []
    coords_matxs = []

    atom_coords_lst = []
    node_feats = []
    node_pairs = []
    edge_feats_all = []

    assert coords_type == 'frac_coords' or coords_type == 'cart_coords'

    storage_list = []
    max_nodes = 0
    for file in os.listdir(zeo_dir):
        t = time.time()
        if file[3:] == '.cif':
            zeo_code = file[:3]
            full_dir = os.path.join(zeo_dir, file)
            structure = Structure.from_file(full_dir)

            # Select appropriate atoms
            if si_only:
                atom_indices = np.array([i for i, site in enumerate(structure) if site.specie.symbol == 'Si'])
                frac_coords = structure.frac_coords[atom_indices]
                cart_coords = structure.cart_coords[atom_indices]
            else:
                atom_indices = np.array([i for i, site in enumerate(structure)])
                frac_coords = structure.frac_coords
                cart_coords = structure.cart_coords
            # if you want to turn regression into classification
            if binned_coords:
                frac_coords = bin_coords(frac_coords)
            if coords_type == 'cart_coords':
                atom_coords = cart_coords
            else:
                atom_coords = frac_coords

            #order atoms by x, then y, then z
            sort_order = np.lexsort((atom_coords[:, 2], atom_coords[:, 1], atom_coords[:, 0]))
            atom_coords = atom_coords[sort_order]
            atom_indices = atom_indices[sort_order]


            # exclude unit cells with more than threshold number of atoms
            num_nodes, width = atom_coords.shape
            if num_nodes > num_nodes_limit:
                continue

            # Build k-NN edges (k=4) based on Euclidean distance
            src = []
            dst = []
            dist_matx = torch.zeros((len(atom_indices), len(atom_indices)))
            #edge_pairs = []
            for local_idx, i in enumerate(atom_indices):
                # get the neighbors for each atom within 8 angstroms
                # get_neighbors applies minimum image convention to account for periodic boundary conditions
                neighbors = structure.get_neighbors(structure[i], r=8.0)
                if si_only:
                    relevant_neighbors = [n for n in neighbors if n.specie.symbol == 'Si']
                else:
                    relevant_neighbors = neighbors
                if len(relevant_neighbors) < 4:
                    print(f"Warning: {zeo_code} site {i} has <4 tetrahedral neighbors, increase radius")

                # rank order neighbors by distance, keep the top 4
                sorted_nns = sorted(relevant_neighbors, key=lambda n: n.nn_distance)[:4]

                for nn in sorted_nns:
                    j = nn.index
                    if j in atom_indices:
                        j_local = atom_indices.tolist().index(j)
                        src.append(local_idx)
                        dst.append(j_local)
                        dist_matx[local_idx, j_local] = nn.nn_distance

            storage_list.append((zeo_code, src, dst, atom_coords, num_nodes, width, dist_matx))
            if num_nodes > max_nodes:
                max_nodes = num_nodes

    for info in storage_list:
        zeo_code, src_temp, dst_temp, atom_coords, num_nodes, width, dist_matx = info
        atom_coords = np.hstack([atom_coords, np.ones((num_nodes, 1))]) # add column of 1s to specify that there are atoms
        atom_coords = np.vstack([atom_coords, np.zeros((max_nodes-num_nodes, width+1))]) # pad with zeros for ghost nodes
        atom_coords = torch.tensor(atom_coords, dtype=torch.float)

        # Create graph
        g = dgl.graph((src, dst), num_nodes=len(atom_coords))
        g = dgl.add_self_loop(g)

        #get adjacency matrix
        adj = torch.zeros((max_nodes, max_nodes), dtype=torch.float)
        adj[src_temp, dst_temp] = 1
        # for i in range(num_nodes):
        #     adj[i,i] = 1
        symmetric = torch.all(adj == adj.t())

        #Coords matrix
        coords_mat = torch.zeros((3, max_nodes, max_nodes), dtype=torch.float)
        for i,j in zip(src, dst):
            # print(coords_mat[:,i,j].shape, atom_coords[j,:3].shape)
            coords_mat[:,i,j] = atom_coords[j,:3]
            coords_mat[:,i,i] = atom_coords[i,:3]

        if meshgrid_nodes:
            vals = torch.arange(max_nodes)
            src, dst = torch.meshgrid(vals, vals, indexing='ij') # Create a grid of all (i, j) pairs
            src, dst = src.flatten(), dst.flatten() # Flatten and filter out self-pairs
            mask = src != dst
            src, dst = src[mask], dst[mask]
            all_pairs = torch.stack((src, dst), dim=1).unsqueeze(1)
            connected_pairs = torch.stack((torch.tensor(src_temp), torch.tensor(dst_temp)), dim=1).unsqueeze(0)
            matches = (all_pairs == connected_pairs).all(dim=2)
            edge_feats = matches.any(dim=1).float().unsqueeze(1)
        else:
            src = torch.tensor(src_temp)
            dst = torch.tensor(dst_temp)
            edge_feats = None

        # Add node features
        g.ndata['feats'] = atom_coords
        if exclude_asymmetric and symmetric == False:
            continue
        else:
            graphs.append(g)
            adj_matxs.append(adj)
            zeo_codes.append(zeo_code)
            coords_matxs.append(coords_mat)

            atom_coords_lst.append(atom_coords[:,:3])
            node_feats.append(atom_coords[:,3:])
            node_pairs.append((src, dst))
            edge_feats_all.append(edge_feats)
            # print('{} adj matx symmetric: {}'.format(zeo_code, symmetric))

    if return_graphs:
        return graphs, adj_matxs, coords_matxs, zeo_codes
    return atom_coords_lst, node_feats, node_pairs, edge_feats_all, adj_matxs, zeo_codes

def bin_coords(coords: np.ndarray, bin_width=0.01) -> np.ndarray:
    """
    Bins a Nx3 NumPy array of values in [0,1] into one-hot encodings with right-inclusive bins of width `bin_width`.
    Returns a NumPy array of shape Nx(3 * num_bins).
    """
    N, D = coords.shape
    assert D == 3, "Input must have shape Nx3"

    # Define bin edges for right-inclusive behavior
    bin_edges = np.arange(0, 1 + bin_width, bin_width)  # length = num_bins + 1
    num_bins = len(bin_edges) - 1

    binned_features = []
    for i in range(D):
        col = coords[:, i]
        bin_idx = np.digitize(col, bin_edges, right=True) - 1
        bin_idx = np.clip(bin_idx, 0, num_bins - 1)  # ensure within valid range

        # One-hot encode
        one_hot = np.zeros((N, num_bins))
        one_hot[np.arange(N), bin_idx] = 1.0
        binned_features.append(one_hot)

    return np.concatenate(binned_features, axis=1)  # shape: (N, 3 * num_bins)

def prepare_dgl_batch(
    batch: Tuple[dgl.DGLGraph, torch.Tensor], device=None, non_blocking=False
):
    """Send batched dgl crystal graph to device."""
    g, t = batch
    batch = (
        g.to(device, non_blocking=non_blocking),
        t
    )

    return batch

class GraphsOnlyDataset(DGLDataset):
    """
    Dataset of crystal DGLGraphs.
    
    """

    def __init__(self, graphs, adj_matxs, zeolite_codes):
        """Pytorch Dataset for atomistic graphs.

        `graphs`: DGLGraph representations corresponding to rows in `df`
        `line_graphs`: DGLGraph representations corresponding to rows in `df`
        `labels`: key for label column in `df`
        """
        self.graphs = graphs
        self.adj_matxs = adj_matxs
        self.zeolite_codes = zeolite_codes
        self.prepare_batch = prepare_dgl_batch

    def __len__(self):
        """Get length."""
        return len(self.zeolite_codes)

    def __getitem__(self, idx):
        """Get StructureDataset sample."""
        g = self.graphs[idx]
        adj_matx = self.adj_matxs[idx]
        code = self.zeolite_codes[idx]

        return g, adj_matx, code

    @staticmethod
    def collate(samples):
        """Dataloader helper to batch graphs cross `samples`."""
        graphs, adj_matxs, zeolite_codes = map(list, zip(*samples))
        batched_graph = dgl.batch(graphs)
        return batched_graph, adj_matxs, zeolite_codes

class CoordsOnlyDataset(Dataset):
    """
    Dataset of 3D crystal coordinates for CNN.
    """

    def __init__(self, coords_matxs, zeolite_codes):
        self.coords_matxs = coords_matxs
        self.zeolite_codes = zeolite_codes

    def __len__(self):
        """Get length."""
        return len(self.zeolite_codes)

    def __getitem__(self, idx):
        """Get StructureDataset sample."""
        coords_matx = self.coords_matxs[idx]
        code = self.zeolite_codes[idx]

        return coords_matx, code

class EGNNDataset(Dataset):
    """
    Dataset for EGNN and EGAE.
    """

    def __init__(self, node_feats, coords, edge_feats, adj, node_pairs, zeolite_codes):
        self.node_feats = node_feats
        self.coords = coords
        self.node_pairs = node_pairs
        self.edge_feats = edge_feats
        self.adj = adj
        self.zeolite_codes = zeolite_codes

    def __len__(self):
        """Get length."""
        return len(self.zeolite_codes)

    def __getitem__(self, idx):
        """Get StructureDataset sample."""
        node_feats = self.node_feats[idx]
        coords = self.coords[idx]
        edge_feats = self.edge_feats[idx]
        adj = self.adj[idx]
        node_pairs = self.node_pairs[idx]
        code = self.zeolite_codes[idx]

        return node_feats, coords, edge_feats, adj, node_pairs, code