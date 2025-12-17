import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, BertPreTrainedModel


class GatedFusion(nn.Module):
    def __init__(self, hidden_size, visual_dim=0, dropout_prob=0.1):
        super().__init__()
        self.use_visual = visual_dim > 0
        if self.use_visual:
            self.visual_proj = nn.Linear(visual_dim, hidden_size)

        input_dim = hidden_size * 2
        if self.use_visual:
            input_dim += hidden_size

        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )
        nn.init.constant_(self.gate_net[-2].bias, -2.0)
        self.dropout = nn.Dropout(dropout_prob)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, h_global, h_graph, h_visual=None):
        features = [h_global, h_graph]
        if self.use_visual and h_visual is not None:
            h_visual_proj = self.visual_proj(h_visual)
            features.append(h_visual_proj)

        combined = torch.cat(features, dim=-1)
        g = self.gate_net(combined)

        weighted_sum = (1 - g) * h_global + g * h_graph
        if self.use_visual and h_visual is not None:
            weighted_sum = weighted_sum + 0.1 * h_visual_proj

        return self.layer_norm(weighted_sum)


class NodeFeatureInitializer(nn.Module):
    def __init__(self, hidden_size, max_nodes=32):
        super().__init__()
        self.max_nodes = max_nodes
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, sequence_output, node_to_token_mask=None):
        if node_to_token_mask is None:
            batch_size = sequence_output.size(0)
            return torch.zeros(batch_size, self.max_nodes, sequence_output.size(2), device=sequence_output.device)

        node_feats = torch.bmm(node_to_token_mask, sequence_output)

        sum_mask = node_to_token_mask.sum(dim=2, keepdim=True)
        sum_mask = torch.clamp(sum_mask, min=1e-9)

        node_feats = node_feats / sum_mask

        return self.layer_norm(node_feats)


class RelationalGraphLayer(nn.Module):
    def __init__(self, hidden_size, num_relations=7):
        super().__init__()
        self.num_relations = num_relations
        self.hidden_size = hidden_size

        self.w_rel = nn.Linear(hidden_size, hidden_size * num_relations)
        self.att_linear = nn.Linear(2 * hidden_size, 1)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index, edge_type):
        batch_size, num_nodes, hidden = x.size()
        device = x.device

        x_trans_all = self.w_rel(x).view(batch_size, num_nodes, self.num_relations, hidden).transpose(1, 2)

        adj = torch.zeros(batch_size, self.num_relations, num_nodes, num_nodes, device=device)

        num_edges = edge_index.size(2)
        batch_idx = torch.arange(batch_size, device=device).view(-1, 1).expand(-1, num_edges).flatten()
        src_idx = edge_index[:, 0, :].flatten()
        tgt_idx = edge_index[:, 1, :].flatten()
        rel_idx = edge_type.flatten()

        valid_mask = (src_idx < num_nodes) & (tgt_idx < num_nodes) & (rel_idx < self.num_relations)
        adj[batch_idx[valid_mask], rel_idx[valid_mask], src_idx[valid_mask], tgt_idx[valid_mask]] = 1.0

        x_src = x_trans_all.unsqueeze(3).expand(-1, -1, -1, num_nodes, -1)
        x_tgt = x.unsqueeze(1).unsqueeze(1).expand(-1, self.num_relations, num_nodes, -1, -1)

        attn_logits = self.att_linear(torch.cat([x_src, x_tgt], dim=-1)).squeeze(-1)
        attn_logits = attn_logits.masked_fill(adj == 0, -1e9)
        alpha = torch.sigmoid(attn_logits) * adj

        aggr_msg = torch.matmul(alpha.transpose(2, 3), x_trans_all)
        out = aggr_msg.sum(dim=1)

        return F.relu(x + out)


class RobertaAdaLoGN(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config)
        self.node_init = NodeFeatureInitializer(config.hidden_size, max_nodes=32)
        self.pivot_proj = nn.Linear(1, config.hidden_size)

        self.gnn_layers = nn.ModuleList([
            RelationalGraphLayer(config.hidden_size, num_relations=7),
            RelationalGraphLayer(config.hidden_size, num_relations=7)
        ])

        self.fusion = GatedFusion(config.hidden_size, visual_dim=0)

        self.classifier = nn.Sequential(
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, config.num_labels)
        )
        self.init_weights()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None, head_mask=None,
                inputs_embeds=None, labels=None, graph_data=None, visual_feats=None):
        # 1. 维度展平 [Batch, Options, Seq] -> [Batch*Options, Seq]
        num_choices = 1
        if input_ids.dim() == 3:
            batch_size, num_choices, seq_len = input_ids.shape
            input_ids = input_ids.view(-1, seq_len)
            if attention_mask is not None: attention_mask = attention_mask.view(-1, seq_len)
            if token_type_ids is not None: token_type_ids = token_type_ids.view(-1, seq_len)
            if position_ids is not None: position_ids = position_ids.view(-1, seq_len)

            if graph_data is not None:
                new_graph_data = {}
                for k, v in graph_data.items():
                    if v is not None:
                        new_graph_data[k] = v.view(-1, *v.shape[2:])
                    else:
                        new_graph_data[k] = None
                graph_data = new_graph_data
        else:
            batch_size = input_ids.shape[0]

        # 2. RoBERTa 编码
        outputs = self.roberta(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                               position_ids=position_ids, head_mask=head_mask, inputs_embeds=inputs_embeds)
        sequence_output = outputs[0]
        # 修复：使用 CLS Token 而非 Pooler (v2.11 Pooler 是随机初始化的)
        h_global = sequence_output[:, 0, :]

        # 3. 图推理
        h_nodes = None  # 初始化为 None
        node_mask = None

        if graph_data is not None:
            edge_index = graph_data['edge_index']
            edge_type = graph_data['edge_type']
            pivot_vals = graph_data['pivot_features']
            nt_mask = graph_data.get('node_to_token_mask', None)

            # 获取 node_mask 用于输出
            if 'node_mask' in graph_data:
                node_mask = graph_data['node_mask']

            # 初始化节点
            h_nodes = self.node_init(sequence_output, nt_mask)
            h_pivot = self.pivot_proj(pivot_vals)
            h_nodes = h_nodes + h_pivot

            # GNN 推理
            for gnn in self.gnn_layers:
                h_nodes = gnn(h_nodes, edge_index, edge_type)

            # Graph Pooling
            scores = torch.bmm(h_nodes, h_global.unsqueeze(2))
            alphas = F.softmax(scores, dim=1)
            h_graph = torch.sum(h_nodes * alphas, dim=1)
        else:
            h_graph = torch.zeros_like(h_global)

        # 4. 融合
        h_final = self.fusion(h_global, h_graph, h_visual=visual_feats)
        logits = self.classifier(h_final)

        # 5. 维度恢复
        if num_choices > 1:
            if self.num_labels == 1:
                reshaped_logits = logits.view(batch_size, num_choices)
            else:
                reshaped_logits = logits.view(batch_size, num_choices, self.num_labels)
        else:
            reshaped_logits = logits

        outputs = (reshaped_logits,) + outputs[2:]

        # 6. Loss 计算
        if labels is not None:
            if num_choices > 1 and self.num_labels == 1:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(reshaped_logits, labels)
            elif self.num_labels == 1:
                loss_fct = nn.MSELoss()
                loss = loss_fct(reshaped_logits.view(-1), labels.view(-1))
            else:
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(reshaped_logits.view(-1, self.num_labels), labels.view(-1))
            outputs = (loss,) + outputs

        # 7. 准备 Visual Stream 接口数据
        # 确保 h_nodes 和 node_mask 存在 (Fallback 逻辑)
        if h_nodes is None:
            h_nodes = torch.zeros(
                h_global.size(0),
                self.node_init.max_nodes,
                self.config.hidden_size,
                device=h_global.device
            )

        if node_mask is None:
            node_mask = torch.zeros(
                h_global.size(0),
                self.node_init.max_nodes,
                device=h_global.device
            )

        vis_interface_dict = {
            "h_final": h_final,  # [Batch*N, Hidden]
            "h_graph": h_graph,  # [Batch*N, Hidden]
            "h_nodes": h_nodes,  # [Batch*N, 32, Hidden] -> 关键特征
            "node_mask": node_mask  # [Batch*N, 32] -> 关键掩码
        }

        outputs = outputs + (vis_interface_dict,)

        return outputs