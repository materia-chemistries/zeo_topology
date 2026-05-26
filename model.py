from dgl.nn import GraphConv, AvgPooling
import torch
import torch.nn as nn
import torch.nn.functional as F

###########################
##########GCN VAE##########
###########################
class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_conv):
        super(GCN, self).__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([GraphConv(hidden_dim, hidden_dim) for i in range(num_conv)])
        self.readout = AvgPooling()
        self.fc_mu = nn.Linear(hidden_dim, hidden_dim)
        self.fc_sigma = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, g, node_features):
        h = self.fc(node_features)
        h = F.relu(h)
        for i in range(len(self.convs)):
            h = self.convs[i](g, h)
            h = F.relu(h)
        h = self.readout(g, h)
        mu = self.fc_mu(h)
        sigma = self.fc_sigma(h)
        return mu, sigma

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, coords_dim):
        super(MLP, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.coords_dim = coords_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.net = nn.ModuleList()
        
        # input layer
        self.net.append(nn.Linear(self.input_dim, self.hidden_dim))
        self.net.append(nn.ReLU())
        # hidden layers
        for i in range(num_layers-2):
            self.net.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            self.net.append(nn.ReLU())
        # output layer
        self.net.append(nn.Linear(self.hidden_dim, self.output_dim))
    
    def forward(self, x):
        for layer in self.net:
            x = layer(x)
        coords = x.reshape(-1, self.coords_dim)
        return coords

class TopoGraphVAE(nn.Module):
    def __init__(self, encoder, decoder):
        super(TopoVAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, g, node_features):
        mu, sigma = self.encoder(g, node_features)
        epsilon = torch.randn_like(sigma)
        z = mu+sigma*epsilon
        coords = self.decoder(z)
        return coords, mu, sigma

###########################
#########Conv VAE##########
###########################

class ConvEncoder(nn.Module):
    def __init__(self):
        super(ConvEncoder, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),  # -> (32, 48, 48)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # -> (64, 24, 24)
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # -> (128, 12, 12)
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), # -> (256, 6, 6)
            nn.ReLU(),
            nn.Flatten(),  # -> (256*6*6,)
        )
        self.fc = nn.Linear(256 * 6 * 6, 128)

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x
    
class DeconvDecoder(nn.Module):
    def __init__(self):
        super(DeconvDecoder, self).__init__()
        self.fc = nn.Linear(128, 256 * 6 * 6)
        self.deconv = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1), # -> (128, 12, 12)
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # -> (64, 24, 24)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # -> (32, 48, 48)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),    # -> (3, 96, 96)
            nn.Sigmoid()  # Assuming input values are normalized [0,1]
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 256, 6, 6)
        x = self.deconv(x)
        return x

class TopoConvVAE(nn.Module):
    def __init__(self, encoder, decoder):
        super(TopoConvVAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
    
    def forward(self, coords_matx):
        latent = self.encoder(coords_matx)
        coords_matx_pred = self.decoder(latent)
        return coords_matx_pred

###########################
#########EGNN VAE##########
###########################

def unsorted_segment_sum(data, segment_ids, num_segments):
    """
    Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`.
    This is effectively a pooling function that sums over user-defined segments.

    Parameters:
        data: Tensor of shape (N, D) — N rows of D-dimensional data.
        segment_ids: Tensor of shape (N,) — each value specifies the segment index (0 to num_segments - 1) that the corresponding row in data belongs to.
        num_segments: Integer — total number of segments (must be ≥ max in segment_ids + 1).

    Returns:
        A tensor of shape (num_segments, D) where row i is the sum of all rows in data where segment_ids == i.
    """
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)  # Init empty result tensor.
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1)).to(data.device)
    result.scatter_add_(0, segment_ids, data)
    return result

def unsorted_segment_mean(data, segment_ids, num_segments):
    """
    Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`.
    This is effectively a pooling function that averages over user-defined segments.

    Parameters:
        data: Tensor of shape (N, D) — N rows of D-dimensional data.
        segment_ids: Tensor of shape (N,) — each value specifies the segment index (0 to num_segments - 1) that the corresponding row in data belongs to.
        num_segments: Integer — total number of segments (must be ≥ max in segment_ids + 1).

    Returns:
        A tensor of shape (num_segments, D) where row i is the mean of all rows in data where segment_ids == i.
    """
    # Code in this block is the same as unsorted_segment_sum
    result_shape = (num_segments, data.size(1))
    result = data.new_full(result_shape, 0)  # Init empty result tensor.
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1)).to(data.device)
    result.scatter_add_(0, segment_ids, data)

    # Counts to turn sum into mean 
    count = data.new_full(result_shape, 0)
    count.scatter_add_(0, segment_ids, torch.ones_like(data))

    return result / count.clamp(min=1)

class E_GCL(nn.Module):
    """
    Equivariant Graph Neural Net with global state and fixed number of nodes per graph.
    Args:
          hidden_dim: dimensionality of hidden layers.
          num_nodes: Maximum number of nodes (for self-attentive pooling).
          global_agg: Global aggregation function ('attn' or 'sum').
          temp: Softmax temperature.
    """

    def __init__(self, input_nf, output_nf, hidden_nf, edges_in_d=0, nodes_att_dim=0, act_fn=nn.ReLU(), recurrent=True, coords_weight=1.0, attention=False, clamp=False, norm_diff=False, tanh=False):
        super(E_GCL, self).__init__()
        input_edge = input_nf * 2
        self.coords_weight = coords_weight
        self.recurrent = recurrent
        self.attention = attention
        self.norm_diff = norm_diff
        self.tanh = tanh
        edge_coords_nf = 1

        # Transformation of edge features
        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge + edge_coords_nf + edges_in_d, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn)

        # Transformation of node features
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf))

        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)

        self.clamp = clamp
        coord_mlp = []
        coord_mlp.append(nn.Linear(hidden_nf, hidden_nf))
        coord_mlp.append(act_fn)
        coord_mlp.append(layer)
        if self.tanh:
            coord_mlp.append(nn.Tanh())
            self.coords_range = nn.Parameter(torch.ones(1))*3
        self.coord_mlp = nn.Sequential(*coord_mlp)


        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid())

        #if recurrent:
        #    self.gru = nn.GRUCell(hidden_nf, hidden_nf)

    def coord2radial(self, edge_index, coord):
        # takes in coordinates of node pairs, returns scalar distance and 3D distance vector
        row, col = edge_index
        coord_diff = coord[row] - coord[col]
        radial = torch.sum((coord_diff)**2, 1).unsqueeze(1)

        # if norm_diff, normalize 3D distance vector using scalar distance length
        if self.norm_diff:
            norm = torch.sqrt(radial) + 1
            coord_diff = coord_diff/(norm)

        return radial, coord_diff

    def edge_model(self, source, target, radial, edge_attr):
        # EDGE MESSAGE
        # source = source node features, target = destination node features
        # radial = scalar distance value between source and dest nodes
        # edge_attr = edge features
        # edge message is simple MLP transformation of concatenated source node, destination node, edge distance, and edge features (much like cgcnn)
        if edge_attr is None:  # Unused.
            out = torch.cat([source, target, radial], dim=1)
        else:
            out = torch.cat([source, target, radial, edge_attr], dim=1)
        out = self.edge_mlp(out)
        if self.attention:
            att_val = self.att_mlp(out)
            out = out * att_val
        return out

    def coord_model(self, coord, edge_index, coord_diff, edge_feat):
        row, col = edge_index
        # scale transformed edge features by distance vector
        trans = coord_diff * self.coord_mlp(edge_feat)
        trans = torch.clamp(trans, min=-100, max=100) #This is never activated but just in case it case it explosed it may save the train
        agg = unsorted_segment_mean(trans, row, num_segments=coord.size(0))
        coord += agg*self.coords_weight
        return coord

    def node_model(self, x, edge_index, edge_attr, node_attr):
        row, col = edge_index
        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.size(0))
        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)
        out = self.node_mlp(agg)
        if self.recurrent:
            out = x + out
        return out, agg

    def forward(self, h, edge_index, coord, edge_attr=None, node_attr=None):
        '''
        Inputs:
            h: node embeddings
            edge_index: source/destination pairs of edges.
            coord: coordinates

        '''
        row, col = edge_index
        # radial = scalar distance, coord_diff = 3D distance vector (difference between coordinates)
        # because coords is updated in an equivariant manner, so is radial
        radial, coord_diff = self.coord2radial(edge_index, coord) 

        # because radial is updated in an equivariant manner, so is edge_feat
        edge_feat = self.edge_model(h[row], h[col], radial, edge_attr) # takes in dest/source node features, scalar distance, edge features (if any)
        coord = self.coord_model(coord, edge_index, coord_diff, edge_feat) # takes in dest/source node features, scalar distance, edge features (if any)
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr) # node features, node pairs (edges), updated edge features, node_attr (if any)
        # coord = self.node_coord_model(h, coord)
        # x = self.node_model(x, edge_index, x[col], u, batch)  # GCN
        return h, coord, edge_attr

class AE_parent(nn.Module):
    """Graph Neural Net with global state and fixed number of nodes per graph.
    Args:
          hidden_dim: Number of hidden units.
          num_nodes: Maximum number of nodes (for self-attentive pooling).
          global_agg: Global aggregation function ('attn' or 'sum').
          temp: Softmax temperature.
    """

    def __init__(self):
        super(AE_parent, self).__init__()

    def encode(self, nodes, edges, edge_attr):
        pass

    def decode(self, x):
        pass

    def decode_from_x(self, x, linear_layer=None, C=10, b=-1, remove_diagonal=False):
        # x = latent embedding of coordinates
        n_nodes = x.size(0)
        x_a = x.unsqueeze(0) # shape ([1, 96, 3]))
        x_b = torch.transpose(x_a, 0, 1) # shape ([96, 1, 3])
        # X below is a matrix
        X = (x_a - x_b) ** 2
        # flatten matrix
        X = X.view(n_nodes ** 2, -1) # shape ([9216, 3])
        #X = torch.sigmoid(self.C*torch.sum(X, dim=1) + self.b)
        if linear_layer is not None:
            X = torch.sigmoid(linear_layer(X))
        else:
            X = torch.sigmoid(C*torch.sum(X, dim=1) + b)
        # reshape back into matrix
        adj_pred = X.view(n_nodes, n_nodes) # shape ([96,96])
        if remove_diagonal:
            adj_pred = adj_pred * (1 - torch.eye(n_nodes).to(self.device))
        return adj_pred

    def forward(self, h, edges, coords, edge_attr=None):
        x = self.encode(h, edges, coords, edge_attr=edge_attr)
        adj_pred = self.decode(x)
        return adj_pred, x
        return h, coord, edge_attr

class AE_EGNN(AE_parent):
    def __init__(self, hidden_nf, K=8, device='cpu', act_fn=nn.SiLU(), n_layers=4, edges_in_d=1, reg = 1e-3, clamp=False):
        super(AE_EGNN, self).__init__()
        self.hidden_nf = hidden_nf
        self.K = K
        self.device = device
        self.n_layers = n_layers
        self.reg = reg
        ### Encoder
        self.add_module("gcl_0", E_GCL(1, self.hidden_nf, self.hidden_nf, edges_in_d=edges_in_d, act_fn=act_fn, recurrent=False, clamp=clamp))
        for i in range(1, n_layers):
            self.add_module("gcl_%d" % i, E_GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=edges_in_d, act_fn=act_fn, recurrent=True, clamp=clamp))
        #self.fc_emb = nn.Linear(self.hidden_nf, self.embedding_nf)

        ### Decoder
        self.w = nn.Parameter(-0.1*torch.ones(1)).to(device)
        self.b = nn.Parameter(torch.ones(1)).to(device)
        self.to(self.device)

    def decode(self, x):
        return self.decode_from_x(x, C=self.w, b=self.b)

    def encode(self, h, edges, coords, edge_attr=None):
        # coords = torch.randn(h.size(0), self.K).to(self.device)
        # h, coords, _ = self._modules["gcl_0"](nodes, edges, coords, edge_attr=edge_attr)
        for i in range(0, self.n_layers):
            # h is node features
            # edges is edge indices
            # coords is coordinates
            h, coords, _ = self._modules["gcl_%d" % i](h, edges, coords, edge_attr=edge_attr)
            coords -= self.reg * coords
            #coords = normalizer(coords)
        return coords