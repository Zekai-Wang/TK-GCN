
clear all;
close all;
clc;
%%
% load ventricular geometry data
% delimiterIn = ' ';
% headerlinesIn = 1;
% temp1 = importdata('Geometry_data/case3_Ventri.txt',delimiterIn,headerlinesIn);
% VER1=temp1.data(1:275,2:4);
% Ven.faces=temp1.data(277:end,2:4);
% 
% Ven.vertices(:,1)=VER1(:,1)*cos(-50/180*pi)-VER1(:,3)*sin(-50/180*pi);
% Ven.vertices(:,2)=VER1(:,2)*cos(20/180*pi)-VER1(:,3)*sin(20/180*pi);
% Ven.vertices(:,3)=VER1(:,3)*cos(-50/180*pi)+VER1(:,1)*sin(-50/180*pi);
% 
% Ven=refinepatch(Ven);

simulationDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(simulationDir);
load(fullfile(projectRoot, 'data', 'Ven.mat'), 'Ven');
%% Calculate Laplacian
L = mesh_laplacian(Ven.vertices,Ven.faces);
lap=L;
%% Time step, cardiac cycle, and duration
deltaT = 0.10; % time-step delta T
T=660;
N = 4*T; % change to 3; original 10

%% AF trigger location, start and end time
AF_start = 0;
AF_end = 2*T; %% obtain data after AF_end
AF_id = 200; % change trig location to generate different potential 310, 315, 318
%%  Initialize arrays
n=size(Ven.vertices,1);
u=zeros(n,1);    v=zeros(n,1);      F=zeros(n,1);
G=zeros(n,1);    rhs_u=zeros(n,1); rhs_v=zeros(n,1); 
%% Aliev-Panfilov model parameters
para=[0.1,8,0.002,0.3,0.3];
a=para(1); c=para(2); e0=para(3); mu1=para(4); mu2=para(5); delta = 10;

%% Show animation or not
animation=1;
if animation==1
    outputDir = fullfile(projectRoot, 'runs', 'matlab');
    if ~isfolder(outputDir), mkdir(outputDir); end
    ReactDiff=VideoWriter(fullfile(outputDir, 'ReactDiff_FEM3D_earlier.avi'));
    ReactDiff.FrameRate=5;
    open(ReactDiff)
end

%%  Time-stepping procedure
t_save=1;
for nt=0:N
    nt
    % stimulus current
    Iex=zeros(n,1);      
    if rem(nt,T) < 3         
         idx=find(abs(lap(313,:))>0);
         Iex(idx) = 1;
    end
    % if nt>AF_start & nt<AF_end % remove this if for healthheart (2T for training)
    %         AF_period = 3;%randi(5)+1;
    %         if rem(nt,T/AF_period) < 3           
    %             idx=find(abs(lap(AF_id,:))>0); %trig location
    %             Iex(idx) = 1;
    %         end 
    % end        
    % Update right-hand-side of linear system
    F = c*u.*(u-a).*(1-u)-u.*v +Iex;
    G = (e0+mu1*v./(u+mu2)).*(-v-c*u.*(u-a-1));

    u = u + deltaT*(F+delta*lap*u);
    v = v + deltaT*G;
    if animation==1
        m=1+round(63*u); m=max(m,1); m=min(m,64);
        trisurf(Ven.faces,Ven.vertices(:,1),Ven.vertices(:,2),Ven.vertices(:,3),m,'facecolor','interp');
        set(gca,'Cameraposition',[10,10,25],'LineWidth',2,'FontWeight','bold');
        view([128, 20]);
        lighting phong
        colormap(jet(64));
        shading interp;
        axis off tight equal;
        %clf
        if rem(nt,10)==1
            frame = getframe(gcf);
            writeVideo(ReactDiff,frame); 
        end 
    end
  %  drawnow       
        U(:,t_save)=u;
        V(:,t_save)=v;
        t_save=t_save+1; %% IF CONDITION
end
if animation == 1
    close(ReactDiff);
end
