import torch 
import torch.nn as nn 
import math


class Encoder(nn.Module):
    def __init__(self,d_model,dropout=0.1,max_len=2048):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0,d_model,2).float() * (-math.log(10000.0)/d_model))

        e = torch.zeros(max_len,d_model)
        e[:,0::2] = torch.sin(position * div_term)
        e[:,1::2] = torch.cos(position * div_term)
        e = e.unsqueeze(0)

        self.register_buffer('e',e)
        
    def forward(self,x):
        x = x+ self.e[:,:x.size(1)]
        return self.dropout(x)

class seq2seq(nn.Module):
    def __init__ (self,vocab_size,d_model=256,nhead=4,num_encoder_layers=4,num_decoder_layers=4,dim_feedforward=1024,dropout=0.1,pad_idx=0,max_len=2048):
        super().__init__()
        
        self.d_model = d_model
        self.pad_idx = pad_idx

        self.src_embedding = nn.Embedding(vocab_size,d_model,padding_idx = pad_idx)
        self.tgt_embedding = nn.Embedding(vocab_size,d_model,padding_idx = pad_idx)

        self.pos_encoder = Encoder(d_model,dropout,max_len)
        self.pos_encoder = Encoder(d_model,dropout,max_len)

        self.transformer = nn.Transformer(d_model=d_model,
                                          nhead=nhead,
                                          num_encoder_layers=num_encoder_layers,
                                          num_decoder_layers=num_decoder_layers,
                                          dim_feedforward=dim_feedforward,
                                          dropout=dropout,
                                          batch_first=True)

        self.fc_out = nn.Linear(d_model,vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def generate_tgt_mask(self,tgt_len,device):
        mask = torch.triu(torch.ones(tgt_len,tgt_len,device = device),diagonal=1)
        mask = mask.masked_fill(mask ==1,float('-inf'))
        return mask 
    
    def make_padding_mask(self,seq):
        return (seq == self.pad_idx)
    
    def encode(self,src):
        src_padding_mask = self.make_padding_mask(src)
        src_emb = self.dropout(self.pos_encoder(self.src_embedding(src)* math.sqrt(self.d_model)))
        memory = self .transformer.encoder(src_emb,src_key_padding_mask=src_padding_mask)
        return memory,src_padding_mask
    
    def decode(self,tgt,memory,src_padding_mask):
        tgt_padding_mask = self.make_padding_mask(tgt)
        tgt_mask = self.generate_tgt_mask(tgt.size(1),tgt.device)

        tgt_emb = self.dropout(self.pos_encoder(self.tgt_embedding(tgt)* math.sqrt(self.d_model)))

        output = self.transformer.decoder(tgt= tgt_emb,memory = memory,tgt_mask = tgt_mask,tgt_key_padding_mask = tgt_padding_mask,memory_key_padding_mask = src_padding_mask)

        return self.fc_out(output)
    def forward(self,src,tgt):
        memory,src_padding_mask = self.encode(src)
        output = self.decode(tgt,memory,src_padding_mask)
        return output


